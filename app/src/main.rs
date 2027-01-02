//! Korat desktop app: a node-graph front end for korat-serve instances, on this machine or over SSH. One window: the
//! instance manager lists the instances; one opens in its place (its backend starts, an SSH tunnel to it opens), the
//! chip at the top left goes back to the list. Opening another stops the one open. Closing the window leaves the app in the
//! menu bar (Windows: the notification area; `tray`), the Agent and the open instance going on; quitting it stops them.
//!
//!   korat                                       the window
//!   korat --theme dark                          in a theme
//!   korat --instance NAME [--agent]             the window, with NAME open (and the Agent's page in view)
//!   korat ... --agent-scene NAME                the Agent page in a state to look at (names: agent_page::scenes), windowed
//!                                               or with --demo; its conversations are written to the data folder
//!   korat --headless --demo <scene> --shot x.png [--size 2400x1500] [--scale 2] [--frames 30]
//!                                               draw a demo scene off screen (scenes: see demo.rs); `--click X,Y;X,Y`
//!                                               clicks there first, one after another
//!   korat --headless --demo <scene> --bench SECONDS [--hz 60] [--input hover|pan|zoom|scroll|views] [--gpu]
//!                                               draw it as a window would, and say how many frames that took and what
//!                                               each cost: time, instructions, pixels shaded
//!   korat --headless --live --run-graph --data <dir> [--instance NAME] [--after SECONDS] [--stop-after] [--shot x.png]
//!   korat --headless --live --instance NAME --wait SECONDS --data <dir>     the instance open that long, its services up
//!                                               open an instance (the first, or NAME) and run its tab in view
//!   korat --headless --live --setup <host> [--home DIR] [--name NAME] [--version V] [--switch-to V] --data <dir>
//!         [--model-dir DIR]... [--stop-after] [--delete-after | --uninstall-after]
//!                                               a new instance the dialog's way (a backend of its own: the newest
//!                                               stable of the release index, or V; another version put in its place if
//!                                               asked), then one text-to-image run; after: the instance deleted the
//!                                               manager's way, or the whole home (KORAT_RELEASES: another index)

// (a window program on Windows: no console of its own; one it was started from is borrowed for what it prints)
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod agent;
mod api;
mod app;
mod brand;
mod compress;
mod conn;
mod count;
mod decode;
mod demo;
#[cfg(all(debug_assertions, target_os = "macos"))]
mod dev_resize;
mod form;
mod formats;
mod graph;
mod hold;
mod i18n;
mod imgops;
mod instances;
mod jobs;
mod library;
mod light;
mod local;
mod look;
#[cfg(target_os = "macos")]
mod mac;
mod machine;
mod media;
mod mesh;
mod net;
mod nodes;
mod ops;
mod options;
mod origin;
mod outputs;
mod pace;
mod page;
mod paint;
mod pano;
mod pdf;
mod pick;
mod pics;
mod plugins;
mod proc;
mod releases;
mod resample;
mod services;
#[cfg(target_os = "macos")]
mod sheet;
mod sound;
mod store;
mod tool_words;
mod tray;
mod ui;
mod update;
mod view;
#[cfg(windows)]
mod win;
mod workflow_tools;

use std::sync::Arc;
use std::time::{Duration, Instant};

use app::App;
use fluent::gpu::SURFACE_FORMAT;
use fluent::ui::{Clipboard, CursorKind, Key, KeyPress, NoClipboard};
use fluent::{Gpu, Renderer, Scene, TextCtx};
use view::{Looks, View, coasting, follow_motion};
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalSize, PhysicalPosition, PhysicalSize};
use winit::event::{ElementState, Ime, MouseButton, MouseScrollDelta, TouchPhase, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy};
use winit::keyboard::{Key as WKey, KeyCode, ModifiersState, NamedKey, PhysicalKey};
use winit::platform::modifier_supplement::KeyEventExtModifierSupplement;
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

// ---------------------------------------------------------------- headless

fn run_headless(args: &Args) -> Result<(), String> {
    let size: (u32, u32) = {
        let s = args.value("--size").unwrap_or("2400x1500");
        let (w, h) = s.split_once('x').ok_or("--size WxH")?;
        (w.parse().map_err(|_| "--size")?, h.parse().map_err(|_| "--size")?)
    };
    let scale: f32 = args.num("--scale", 2.0)?;
    let frames: u32 = args.num("--frames", 30)?;
    let data = args.value("--data").map(std::path::PathBuf::from);
    // (without a folder given, one of its own, gone when this ends)
    let own = data.is_none().then(|| decode::Dir(std::env::temp_dir().join(format!("korat-headless-{}", std::process::id()))));
    let data = data.unwrap_or_else(|| own.as_ref().unwrap().0.clone());
    // (what other threads say when they have something: the window's event loop hears it, here the bench does)
    let woken = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let wake = woken.clone();
    let mut app = App::new(data, Arc::new(move || wake.store(true, std::sync::atomic::Ordering::Relaxed)));
    if args.value("--demo").is_none() {
        nodes::start(&mut app);
    }
    // (and of what draws nothing by itself)
    let quiet = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let wake = quiet.clone();
    app.agent.quiet_wake = Some(Arc::new(move || wake.store(true, std::sync::atomic::Ordering::Relaxed)));
    outputs::clear_temp(&app.data_dir);
    app.system_dark = args.value("--theme") != Some("light");
    if let Some(scene) = args.value("--demo") {
        // (what a scene runs is written in this language too)
        i18n::set(i18n::of_setting(args.value("--lang").unwrap_or_default()));
        demo::load(&mut app, scene)?;
    } else if args.flag("--live") && (args.flag("--run-graph") || args.value("--instance").is_some()) && args.value("--setup").is_none() {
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
    // `--click X,Y;X,Y`: once the scene is drawn, a click at each, half a second apart.
    let clicks: Vec<(f32, f32)> = args.value("--click").unwrap_or("").split(';').filter_map(|p| p.split_once(',')).filter_map(|(x, y)| Some((x.trim().parse().ok()?, y.trim().parse().ok()?))).collect();
    let frames = frames + 30 * clicks.len() as u32;
    if let Some(secs) = args.value("--bench") {
        let secs: f32 = secs.parse().map_err(|_| "--bench SECONDS")?;
        return bench(args, view, &mut text, &mut renderer, &target_view, secs, [&woken, &quiet]);
    }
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
        // (the last of them has 30 frames to show, at least)
        let since = (frame_no + 30 * (clicks.len() as u32 + 1)).checked_sub(frames);
        if let Some((at, step)) = since.and_then(|n| Some((clicks.get(n as usize / 30)?, n % 30))) {
            match step {
                0 => view.input.pointer = Some(*at),
                1 => (view.input.down, view.input.pressed) = (true, true),
                2 => (view.input.down, view.input.released) = (false, true),
                _ => {}
            }
        }
        view.pace.hidden();
        if let Some(looks) = view.frame(&mut text, &mut clipboard).new {
            let submission = view.draw(&mut text, &mut renderer, &target_view, looks);
            let _ = gpu.device.poll(wgpu::PollType::Wait { submission_index: Some(submission), timeout: Some(Duration::from_secs(5)) });
        }
        frame_no += 1;
        std::thread::sleep(Duration::from_millis(16));
    }
    // (textures made in the background for the sizes drawn: in the picture before it is taken)
    for _ in 0..4 {
        if !pics::settle(Duration::from_secs(10)) {
            break;
        }
        view.pace.hidden();
        if let Some(looks) = view.frame(&mut text, &mut clipboard).new {
            let submission = view.draw(&mut text, &mut renderer, &target_view, looks);
            let _ = gpu.device.poll(wgpu::PollType::Wait { submission_index: Some(submission), timeout: Some(Duration::from_secs(5)) });
        }
    }
    if let Some(path) = args.value("--shot") {
        save_png(&gpu, &target, size, path)?;
        println!("wrote {path}");
    }
    if !view.app.demo && view.app.open.is_some() {
        // (as the window closing: stopped now if asked for, else a moment after this has left, see `hold`)
        view.app.close_instance(script.stop_after);
    }
    app::flush_writes();
    conn::finish_stops(Duration::from_secs(60));
    machine::end_masters();
    Ok(())
}

/// The scene as a window would draw it: a look at every refresh, a frame only when one is due, then how many there were
/// and what each cost. `--input hover|pan|zoom` moves the pointer over the canvas, pans or zooms it all the while,
/// `scroll` turns the wheel over the middle of the page, `views` runs the views every refresh; `--gpu` waits for each
/// frame drawn and says how long that took; `--hz` is the display's rate (0: no waiting).
fn bench(args: &Args, mut view: View, text: &mut TextCtx, renderer: &mut Renderer, target: &wgpu::TextureView, secs: f32, [woken, quiet]: [&std::sync::atomic::AtomicBool; 2]) -> Result<(), String> {
    let hz: f64 = args.num("--hz", 60.0)?;
    let input = args.value("--input").unwrap_or("none");
    // (fonts, pictures and the first layouts are not what is measured)
    let warm = 2.0f32.min(secs * 0.4);
    let (cx, cy) = (view.size_px.0 as f32 / view.scale * 0.5, view.size_px.1 as f32 / view.scale * 0.5);
    view.pace.input();
    let begun = Instant::now();
    let (mut tick, mut frames, mut painted, mut drawn, mut cpu) = (0u32, 0u64, 0u64, 0u64, Duration::ZERO);
    // (`--gpu`: each frame drawn waited for, which is about how long the GPU took to draw it)
    let (wait_gpu, mut gpu) = (args.flag("--gpu"), Duration::ZERO);
    let mut phases = [0u64; 4];
    // Instructions: making the frame, drawing it, both this thread's; then every thread's from the end of the warm-up.
    let (mut made, mut sent, mut all) = (0u64, 0u64, None);
    let mut shaded = [0f64; 3];
    while begun.elapsed().as_secs_f32() < secs {
        if all.is_none() && begun.elapsed().as_secs_f32() >= warm {
            all = Some(count::process());
        }
        match input {
            // (what a frame that runs the views costs, whether or not one is wanted)
            "views" => view.pace.hidden(),
            "scroll" => {
                (view.input.pointer, view.input.scroll_is_pixels) = (Some((cx, cy)), true);
                view.input.scroll = if tick / 120 % 2 == 0 { 6.0 } else { -6.0 };
                view.pace.pointer();
            }
            "hover" => {
                let a = tick as f32 * 0.05;
                view.pointer_moved((cx + a.cos() * 300.0, cy + a.sin() * 200.0));
            }
            "pan" => {
                view.app.saved.trackpad_pans = true;
                (view.input.pointer, view.input.scroll_is_pixels) = (Some((cx, cy)), true);
                view.input.scroll_x = if tick / 60 % 2 == 0 { 4.0 } else { -4.0 };
                view.pace.input();
            }
            "zoom" => {
                // (a trackpad zooming in and out by turns: pictures change size every frame)
                view.app.saved.trackpad_pans = false;
                (view.input.pointer, view.input.scroll_is_pixels) = (Some((cx, cy)), true);
                view.input.scroll = if tick / 60 % 2 == 0 { 2.0 } else { -2.0 };
                view.pace.input();
            }
            _ => {}
        }
        if woken.swap(false, std::sync::atomic::Ordering::Relaxed) {
            view.pace.work(Instant::now());
        }
        if quiet.swap(false, std::sync::atomic::Ordering::Relaxed) && agent::between_frames(&mut view.app) {
            view.pace.work(Instant::now());
        }
        if view.pace.due(Instant::now()) || input == "views" {
            let (t, c0) = (Instant::now(), count::thread());
            let new = view.frame(text, &mut NoClipboard).new;
            let c1 = count::thread();
            let mut c2 = c1;
            let mut waited = Duration::ZERO;
            if let Some(looks) = new {
                let submission = view.draw(text, renderer, target, looks);
                c2 = count::thread();
                if wait_gpu {
                    let w = Instant::now();
                    let _ = renderer.gpu.device.poll(wgpu::PollType::Wait { submission_index: Some(submission), timeout: Some(Duration::from_secs(5)) });
                    waited = w.elapsed();
                }
            }
            if begun.elapsed().as_secs_f32() >= warm {
                let p = fluent::el::last_render_phases();
                frames += 1;
                drawn += u64::from(new.is_some());
                (made, sent) = (made + (c1 - c0), sent + (c2 - c1));
                if new.is_some() {
                    for (sum, n) in shaded.iter_mut().zip(pixels_shaded(&view.shown, view.size_px)) {
                        *sum += n;
                    }
                }
                cpu += t.elapsed() - waited;
                gpu += waited;
                // (no layout: the last tree painted again)
                painted += u64::from(p.tree == 0);
                for (sum, us) in phases.iter_mut().zip([p.tree, p.layout, p.input, p.paint]) {
                    *sum += u64::from(us);
                }
            }
            let _ = renderer.gpu.device.poll(wgpu::PollType::Poll);
        }
        tick += 1;
        // (`--hz 0`: one after another, for a profile)
        if hz > 0.0 {
            std::thread::sleep((begun + Duration::from_secs_f64(f64::from(tick) / hz)).saturating_duration_since(Instant::now()));
        }
    }
    let n = frames.max(1);
    let [tree, layout, hit, paint] = phases.map(|us| us / n);
    let (boxes, glyphs) = view.shown.counts();
    let layers = view.shown.layers.iter().filter(|l| !l.rects.is_empty() || !l.images.is_empty() || !l.glyphs.is_empty()).count();
    println!(
        "{:.1} frames/s ({painted} of {frames} without the views, {drawn} drawn), {} us each (tree {tree}, layout {layout}, input {hit}, paint {paint}); {boxes} boxes, {glyphs} glyphs, {layers} layers",
        frames as f32 / (secs - warm),
        cpu.as_micros() as u64 / n
    );
    let whole = count::process().saturating_sub(all.unwrap_or_default());
    let million = |n: f64| n / 1e6;
    println!("instructions: {:.3} M a frame made, {:.3} M a frame drawn; the process {:.1} M a second", million(made as f64 / n as f64), million(sent as f64 / drawn.max(1) as f64), million(whole as f64) / f64::from(secs - warm));
    let [ground, boxes, words] = shaded.map(|p| p / drawn.max(1) as f64 / f64::from(view.size_px.0 * view.size_px.1));
    println!("pixels shaded a frame drawn, in windows: ground {ground:.3}, boxes and pictures {boxes:.3}, glyphs {words:.3}");
    if wait_gpu {
        println!("GPU: {} us a frame drawn", gpu.as_micros() as u64 / drawn.max(1));
    }
    Ok(())
}

/// How many pixels the GPU runs a shader for to draw a scene: the ground's, the boxes' and pictures', the glyphs'.
fn pixels_shaded(scene: &Scene, size: (u32, u32)) -> [f64; 3] {
    let window = [0.0, 0.0, size.0 as f32, size.1 as f32];
    let area = |r: [f32; 4], clip: [f32; 4], grow: f32| {
        let side = |at: usize| ((r[at] + r[at + 2] + grow).min(clip[at + 2]).min(window[at + 2]) - (r[at] - grow).max(clip[at]).max(0.0)).max(0.0);
        f64::from(side(0)) * f64::from(side(1))
    };
    let mut sums = [if scene.ground_covered { 0.0 } else { f64::from(size.0) * f64::from(size.1) }, 0.0, 0.0];
    for layer in scene.layers.iter() {
        sums[1] += layer.rects.iter().map(|b| area(b.rect, b.clip, 1.0)).sum::<f64>();
        sums[1] += layer.images.iter().map(|i| area(i.inst.rect, i.inst.clip, 0.0)).sum::<f64>();
        sums[2] += layer.glyphs.iter().map(|g| area([g.pos[0], g.pos[1], f32::from(g.size[0]), f32::from(g.size[1])], g.clip.map(f32::from), 0.0)).sum::<f64>();
    }
    sums
}

/// A `--live` scripted run: the instance opens (made first with `--setup`), its backend starts, the tab in view runs
/// as Run does, every node is reported; the instance stops after (`--stop-after`), the backend is uninstalled
/// (`--uninstall-after`).
struct Script {
    active: bool,
    stage: u8,
    stop_after: bool,
    /// the run begins this long after the start
    after: Duration,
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
    /// the nodes last reported at work
    running: String,
}

impl Script {
    fn from(args: &Args) -> Self {
        let setup = args.value("--setup").map(str::to_owned);
        Self {
            active: args.flag("--live") && (args.flag("--run-graph") || setup.is_some()),
            stage: if setup.is_some() { 20 } else { 0 },
            stop_after: args.flag("--stop-after"),
            after: Duration::from_secs_f32(args.num("--after", 0.0).unwrap_or_default()),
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
            running: String::new(),
        }
    }
}

/// The `--setup` stages: the new-instance dialog driven as a person would.
fn setup_step(app: &mut App, s: &mut Script) -> bool {
    let say = |s: &Script, what: String| eprintln!("[{:6.1}s] {what}", s.started.elapsed().as_secs_f32());
    let settled = |app: &App| !app.setup.busy && app.setup.probe.is_some() && !app.setup.releases_busy;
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
            } else if !app.setup.busy && app.setup.error.is_some() {
                report(app, s);
                return true;
            }
        }
        23 => {
            if s.switch_to.is_none() {
                s.stage = 26;
                return false;
            }
            ui::connect::open_details(app, s.id);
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
            machine::save(app);
            s.stage = 25;
        }
        25 if !app.setup.busy && (app.setup.note.is_some() || app.setup.error.is_some()) => {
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
            let first = app.conn.models["diffusion_models"].as_array().into_iter().flatten().find(|m| m["role"] == "dit" && m["family"] != "");
            let fam = first.and_then(|m| m["family"].as_str()).unwrap_or_default().to_owned();
            let g = &mut app.graph;
            g.nodes.clear();
            g.wires.clear();
            let c = graph::add_chain(g, 0.0, 0.0, &fam);
            let out = g.add(graph::Op::SaveAny, 1440.0, 0.0);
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
            // (an instance with no engine has no machine to come online)
            if !app.engine() && app.open.is_some() && app.conn.link == conn::Link::Online && s.started.elapsed() >= s.after {
                say(s, format!("no engine; running the workflow ({} nodes)", app.graph.nodes.len()));
                graph::enqueue(app, None, None, 1);
                s.stage = 2;
                return false;
            }
            if app.conn.link == conn::Link::Online && app.conn.info.is_object() && s.started.elapsed() >= s.after {
                let info = &app.conn.info;
                let fams: Vec<&str> = info["families"].as_object().map(|f| f.keys().map(String::as_str).collect()).unwrap_or_default();
                say(s, format!("online: {} backend {} device {} families {fams:?} diffusion models {:?}", info["name"].as_str().unwrap_or(""), info["version"].as_str().unwrap_or("?"), info["device"], app.conn.models["diffusion_models"].as_array().into_iter().flatten().filter_map(|m| m["name"].as_str()).collect::<Vec<_>>()));
                graph::refresh_families(app);
                say(s, format!("running the workflow ({} nodes)", app.graph.nodes.len()));
                graph::enqueue(app, None, None, 1);
                s.stage = 2;
            }
        }
        2 => {
            // (which nodes run, and their steps, as the canvas shows them)
            let now: Vec<String> = app
                .graph
                .nodes
                .iter()
                .filter(|n| n.state == graph::State::Running)
                .map(|n| match n.job.and_then(|j| app.jobs.get(&j)) {
                    Some(j) if j.total > 0 => format!("{} {} {}/{}", n.name(), j.stage, j.step, j.total),
                    Some(j) => format!("{} {}", n.name(), j.stage),
                    None => n.name(),
                })
                .collect();
            let now = now.join(" | ");
            if now != s.running {
                say(s, format!("running: {now}"));
                s.running = now;
            }
            if app.graph.run.is_some() || !app.graph.queue.is_empty() {
                return false;
            }
            for f in &app.graph.done {
                say(s, format!("run #{} {}: {} ({})", f.no, f.label, f.words, if f.ok { "ok" } else { "failed" }));
            }
            for n in &app.graph.nodes {
                let jobs: Vec<String> = n.shown.iter().filter_map(|j| app.jobs.get(j)).map(|j| format!("{} {:?} accel {} loras {}", j.state, j.file, j.params["accel"], j.params["loras"])).collect();
                say(s, format!("node {} {}: {:?} {} {}", n.id, n.name(), n.state, n.ms.map(|ms| format!("{ms} ms")).unwrap_or_default(), jobs.join(" | ")));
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
                ui::connect::open_details(app, s.id);
                s.stage = 4;
                return false;
            }
            return true;
        }
        4 if !app.setup.busy && app.setup.probe.is_some() => {
            say(s, "uninstalling".into());
            machine::uninstall(app);
            s.stage = 5;
        }
        5 if !app.setup.busy && (app.setup.note.is_some() || app.setup.error.is_some()) => {
            say(s, format!("uninstall: {:?} {:?}", app.setup.note, app.setup.error));
            s.stage = 6;
        }
        6 if !app.setup.busy && app.setup.probe.is_some() => {
            let p = app.setup.probe.clone().and_then(|p| p.ok()).unwrap_or_default();
            say(s, format!("after uninstall: installed {}, bin {:?}", p.installed(), p.bin));
            return true;
        }
        7 if !app.setup.busy && app.setup.probe.is_some() => {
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
    // (the Agent's page, in one of the states it can be drawn in)
    app.agent.scene = args.value("--agent-scene").map(str::to_owned);
    show_agent(app, args);
}

/// `--agent`: the Agent's page is the one in view (asked again after a scene or an instance was opened, which show
/// their own).
fn show_agent(app: &mut App, args: &Args) {
    if args.flag("--agent") || args.value("--agent-scene").is_some() {
        // (the settings a scene of this app's opened are not in view; a scene of the Agent's opens its own)
        (app.home, app.place) = (true, crate::app::Place::Agent);
    }
}

fn save_png(gpu: &Gpu, texture: &wgpu::Texture, size: (u32, u32), path: &str) -> Result<(), String> {
    let rgba = read_back(gpu, texture, size)?;
    image::save_buffer(path, &rgba, size.0, size.1, image::ColorType::Rgba8).map_err(|e| e.to_string())
}

/// A frame drawn into a texture, as RGBA.
fn read_back(gpu: &Gpu, texture: &wgpu::Texture, size: (u32, u32)) -> Result<Vec<u8>, String> {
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
    Ok(rgba)
}

// ---------------------------------------------------------------- windowed

#[derive(Debug)]
enum UserEvent {
    /// Work posted to the app (its next frame runs it).
    Wake,
    /// Work of the Agent's host that draws nothing by itself (`agent::between_frames`).
    Quiet,
    /// What the menu bar's icon was asked, or somebody who started the app a second time (`tray`).
    Asked(tray::Ask),
    /// Debug builds: a step of `KORAT_DEV_TRAY` (`close,show,quit`): the window's close button, a line of the icon's menu.
    #[cfg(all(debug_assertions, target_os = "macos"))]
    DevTray(String),
    /// Debug builds: a step of `KORAT_DEV_IME` (see `mac::dev`): the input source, a key, the end.
    #[cfg(all(debug_assertions, target_os = "macos"))]
    DevIme(DevIme),
    /// Debug builds: a step of `KORAT_DEV_RESIZE`.
    #[cfg(all(debug_assertions, target_os = "macos"))]
    DevResize(dev_resize::Step),
}

#[cfg(all(debug_assertions, target_os = "macos"))]
#[derive(Debug)]
enum DevIme {
    Select(String),
    /// `mac::roman_only` on or off, as a field that takes Latin letters only gets or loses focus
    Roman(bool),
    Done,
}

/// The window's NSView.
#[cfg(target_os = "macos")]
fn ns_view(window: &Window) -> Option<*mut objc2::runtime::AnyObject> {
    use winit::raw_window_handle::{HasWindowHandle, RawWindowHandle};
    match window.window_handle().ok()?.as_raw() {
        RawWindowHandle::AppKit(handle) => Some(handle.ns_view.as_ptr().cast()),
        _ => None,
    }
}

/// The window's own buttons in the middle of the app's bar (macOS draws them over the content).
fn place_lights(_window: &Window) {
    #[cfg(target_os = "macos")]
    if let Some(view) = ns_view(_window) {
        mac::place_lights(view, f64::from(ui::BAR_H), f64::from(ui::LIGHTS_LEFT));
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
    /// The surface had nothing to draw on at the last try, and how long until the next one.
    blocked: Option<Duration>,
    /// The window system said the window is wholly covered (it says when it no longer is).
    covered: bool,
    /// The window is closed, the app in the menu bar.
    hidden: bool,
    /// It is to be, once it has left full screen (macOS: a window that goes from there leaves an empty Space behind).
    hiding: bool,
    /// `config` changed and the surface was not told: that waits for the GPU, so once, as the next frame starts.
    surface_stale: bool,
    /// The redraw on its way is one this asked for, not one the window system needs.
    asked: bool,
    /// What `pics::handed` was when the GPU last took it all.
    taken: u64,
    title: String,
    /// The input method types Latin letters only, and the input source in use before it did (macOS).
    roman: (bool, Option<String>),
    /// The last frame had native pages in it (the Agent's browser), which move with the picture.
    pages: bool,
    /// Where the window's picture goes to the screen with its native views, and whether it does ([`Win::with_views`]).
    #[cfg(target_os = "macos")]
    sheet: Option<sheet::Sheet>,
    with_views: bool,
    /// Since when it need not: the surface has the picture too, and is seen once it is sure to be on screen.
    leaving: Option<Instant>,
}

/// What a frame is drawn into.
enum Canvas {
    Surface(wgpu::SurfaceTexture),
    #[cfg(target_os = "macos")]
    Sheet(usize),
}

impl Win {
    /// With native pages in the window, or its edge being dragged, a picture goes to the screen in one step with them and with
    /// the window's size. Otherwise as soon as it is made.
    #[cfg(target_os = "macos")]
    fn with_views(&mut self) {
        /// The surface shows what it was given last after this long.
        const SURE: Duration = Duration::from_millis(100);
        if self.sheet.is_some() && (self.pages || ns_view(&self.window).is_some_and(mac::resizing)) {
            (self.with_views, self.leaving) = (true, None);
        } else if self.with_views && self.leaving.is_none() {
            // (drawn even if nothing changed: the surface has an old picture)
            (self.leaving, self.view.looks) = (Some(Instant::now()), None);
        } else if self.leaving.is_some_and(|since| since.elapsed() >= SURE) {
            (self.with_views, self.leaving) = (false, None);
            if let Some(sheet) = &mut self.sheet {
                mac::at_once(|| sheet.hide());
            }
        }
    }

    /// Draws the frame just made into what it goes to the screen with.
    fn draw(&mut self, canvas: &Canvas, looks: Looks) {
        match canvas {
            Canvas::Surface(surface) => {
                self.view.draw(&mut self.text, &mut self.renderer, &surface.texture.create_view(&Default::default()), looks);
            }
            #[cfg(target_os = "macos")]
            Canvas::Sheet(picture) => {
                let Some(sheet) = &self.sheet else { return };
                let sent = self.view.draw(&mut self.text, &mut self.renderer, &sheet.texture(*picture).create_view(&Default::default()), looks);
                if self.leaving.is_some() {
                    match self.acquire_surface() {
                        Some(surface) => {
                            self.renderer.render_again(&self.view.shown, &surface.texture.create_view(&Default::default()));
                            self.gpu.queue.present(surface);
                        }
                        None => self.leaving = Some(Instant::now()),
                    }
                }
                // (a layer shows what is in its picture, drawn or not)
                let _ = self.gpu.device.poll(wgpu::PollType::Wait { submission_index: Some(sent), timeout: Some(Duration::from_millis(100)) });
            }
        }
    }

    /// The end of a frame: the native pages where it drew their panes, and its picture, if it made a new one.
    fn show(&mut self, picture: Option<Canvas>) {
        let Self { view, gpu, .. } = self;
        #[cfg(target_os = "macos")]
        let sheet = &mut self.sheet;
        let show = || {
            let pages = agent::place_pages(&mut view.app);
            match picture {
                Some(Canvas::Surface(surface)) => gpu.queue.present(surface),
                #[cfg(target_os = "macos")]
                Some(Canvas::Sheet(picture)) => {
                    if let Some(sheet) = sheet {
                        sheet.show(picture, view.size_px, view.scale);
                    }
                }
                None => {}
            }
            pages
        };
        #[cfg(target_os = "macos")]
        let pages = if self.with_views { mac::at_once(show) } else { show() };
        #[cfg(not(target_os = "macos"))]
        let pages = show();
        self.pages = pages;
        if let Some(since) = self.leaving {
            self.view.pace.by(since + Duration::from_millis(110));
        }
    }

    /// What the next frame is drawn into. None: nothing for now, and it will be tried again.
    fn acquire(&mut self) -> Option<Canvas> {
        #[cfg(target_os = "macos")]
        if self.with_views {
            if let Some(sheet) = self.sheet.as_mut().filter(|sheet| sheet.refresh.is_none()) {
                let rate = self.window.current_monitor().and_then(|m| m.refresh_rate_millihertz()).filter(|rate| *rate > 0).unwrap_or(60_000);
                sheet.refresh = Some(Duration::from_secs_f64(1e3 / f64::from(rate)));
            }
            let picture = self.sheet.as_mut().and_then(|sheet| sheet.next(&self.gpu, self.view.size_px, !draws_unseen()));
            if let Some(picture) = picture {
                return Some(Canvas::Sheet(picture));
            }
            // (no memory for one: the surface from here on)
            if let Some(mut sheet) = self.sheet.take() {
                sheet.hide();
            }
            (self.with_views, self.leaving) = (false, None);
        }
        self.acquire_surface().map(Canvas::Surface)
    }

    fn ask(&mut self) {
        self.asked = true;
        self.window.request_redraw();
    }

    /// The surface's next texture. None: it has none, and will be tried again.
    fn acquire_surface(&mut self) -> Option<wgpu::SurfaceTexture> {
        if std::mem::take(&mut self.surface_stale) {
            self.surface.configure(&self.gpu.device, &self.config);
        }
        match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f) | wgpu::CurrentSurfaceTexture::Suboptimal(f) => {
                self.blocked = None;
                return Some(f);
            }
            wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated => {
                self.surface.configure(&self.gpu.device, &self.config);
                self.view.pace.hidden();
                self.ask();
            }
            // (covered or minimised. Tried again less and less often, or not at all when the window system will say that
            // it can be seen)
            _ => {
                self.unseen();
                let wait = self.blocked.map_or(BLOCKED_RETRY.0, |w| (w * 2).min(BLOCKED_RETRY.1));
                self.blocked = Some(wait);
                if self.covered {
                    self.view.pace.hidden();
                } else {
                    self.view.pace.retry(Instant::now() + wait);
                }
            }
        }
        self.view.looks = None;
        None
    }

    /// With nothing to draw on: the work posted to the app and to the Agent still runs, all that a frame does but the
    /// frame, and the pictures it hands over still go to the GPU (or out of it), a few at a time, rather than pile up.
    fn unseen(&mut self) {
        self.view.unseen();
        if pics::handed() >= self.taken + 8 {
            self.taken = pics::handed();
            let target = self.gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("unseen"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: SURFACE_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            self.renderer.render(&Scene::default(), &self.view.app.theme(), &target.create_view(&Default::default()), (1, 1));
        }
    }
}

struct Shell {
    args: Args,
    proxy: EventLoopProxy<UserEvent>,
    win: Option<Win>,
    /// Where the app goes on with its window closed. None: nowhere, it ends with it.
    tray: Option<tray::Tray>,
    modifiers: ModifiersState,
    clipboard: SystemClipboard,
    error: Option<String>,
    /// Debug builds: the input source `KORAT_DEV_IME` took the place of.
    #[cfg(all(debug_assertions, target_os = "macos"))]
    dev_ime_before: Option<String>,
    /// Debug builds: what `KORAT_DEV_RESIZE` measures.
    #[cfg(all(debug_assertions, target_os = "macos"))]
    dev_resize: Option<dev_resize::Probe>,
}

/// How soon a surface with nothing to draw on is tried again at first; twice as long after each try, up to the last.
const BLOCKED_RETRY: (Duration, Duration) = (Duration::from_millis(100), Duration::from_secs(1));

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
        place_lights(&window);
        // (where the Agent's native pages go)
        #[cfg(target_os = "macos")]
        if let Some(view) = ns_view(&window) {
            agent::set_native_view(view.cast());
        }
        // (what a Chinese input method types for the punctuation keys: see mac.rs)
        #[cfg(target_os = "macos")]
        mac::install();
        #[cfg(all(debug_assertions, target_os = "macos"))]
        if draws_unseen() {
            mac::dev::always_seen();
        }
        #[cfg(all(debug_assertions, target_os = "macos"))]
        if let Ok(plan) = std::env::var("KORAT_DEV_IME")
            && let Some((source, keys)) = plan.split_once(':')
            && let Some(view) = ns_view(&window)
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
        // (`KORAT_DEV_ROMAN=<input source>`: that source, then a field of Latin letters only gets focus and loses it)
        #[cfg(all(debug_assertions, target_os = "macos"))]
        if let Ok(source) = std::env::var("KORAT_DEV_ROMAN") {
            let proxy = self.proxy.clone();
            std::thread::spawn(move || {
                let pause = |ms| std::thread::sleep(Duration::from_millis(ms));
                pause(2000);
                for step in [DevIme::Select(source), DevIme::Roman(true), DevIme::Roman(false), DevIme::Done] {
                    let _ = proxy.send_event(UserEvent::DevIme(step));
                    pause(1000);
                }
            });
        }
        #[cfg(all(debug_assertions, target_os = "macos"))]
        if let Some(wait) = std::env::var("KORAT_DEV_RESIZE").ok().and_then(|s| s.parse().ok()) {
            let proxy = self.proxy.clone();
            self.dev_resize = Some(dev_resize::Probe::default());
            std::thread::spawn(move || {
                dev_resize::script(Duration::from_secs(wait), |step| {
                    let _ = proxy.send_event(UserEvent::DevResize(step));
                });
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
        // (drawing unseen: a frame waits for no display, which a window on another Space has none of)
        config.present_mode = if draws_unseen() { wgpu::PresentMode::AutoNoVsync } else { wgpu::PresentMode::AutoVsync };
        // (one frame queued: a drag shows up on the next refresh, not two later)
        config.desired_maximum_frame_latency = 1;
        config.view_formats = vec![];
        surface.configure(&gpu.device, &config);
        // SAFETY: the layer is only asked for the one that holds it
        #[cfg(target_os = "macos")]
        let sheet = unsafe { surface.as_hal::<wgpu::hal::api::Metal>() }.and_then(|surface| sheet::Sheet::over((&raw const **surface.render_layer().lock()).cast_mut().cast()));

        let proxy = self.proxy.clone();
        let wake: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
            let _ = proxy.send_event(UserEvent::Wake);
        });
        let mut app = App::new(app::data_dir(), wake);
        nodes::start(&mut app);
        let proxy = self.proxy.clone();
        app.agent.quiet_wake = Some(Arc::new(move || {
            let _ = proxy.send_event(UserEvent::Quiet);
        }));
        app.system_dark = window.theme().is_none_or(|t| t == winit::window::Theme::Dark);
        follow_motion();
        apply_args(&mut app, &self.args);
        match self.args.value("--demo") {
            Some(scene) => demo::load(&mut app, scene)?,
            None => app.check_releases(),
        }
        if let Some(want) = self.args.value("--instance").filter(|_| !app.demo) {
            let id = app.saved.instances.iter().find(|i| i.name == want || i.conn.name == want).map(|i| i.id).ok_or("no such instance")?;
            instances::open(&mut app, id);
        }
        show_agent(&mut app, &self.args);
        let title = title_of(&app);
        window.set_title(&title);
        let mut view = View::new(app, window.scale_factor() as f32, (config.width, config.height));
        view.pace.input();
        window.focus_window();
        window.request_redraw();
        self.win = Some(Win {
            window,
            surface,
            config,
            gpu,
            renderer,
            text,
            view,
            blocked: None,
            covered: false,
            hidden: false,
            hiding: false,
            surface_stale: false,
            asked: false,
            taken: 0,
            title,
            roman: (false, None),
            pages: false,
            #[cfg(target_os = "macos")]
            sheet,
            with_views: false,
            leaving: None,
        });
        Ok(())
    }

    /// The window is closed: the app goes on in the menu bar, where there is one.
    fn hide(&mut self, event_loop: &ActiveEventLoop) {
        if self.tray.is_none() {
            return self.close(event_loop);
        }
        let Some(win) = self.win.as_mut() else { return };
        #[cfg(target_os = "macos")]
        if ns_view(&win.window).is_some_and(mac::full_screen) {
            win.hiding = true;
            win.window.set_fullscreen(None);
            return;
        }
        (win.hidden, win.hiding, win.covered) = (true, false, true);
        win.view.pace.hidden();
        win.view.input = Default::default();
        win.window.set_visible(false);
        agent::window_visible(&mut win.view.app, false);
    }

    /// The window again, in front.
    fn show(&mut self) {
        let Some(win) = self.win.as_mut() else { return };
        win.hiding = false;
        if win.hidden {
            (win.hidden, win.covered, win.blocked) = (false, false, None);
            win.view.looks = None;
            win.window.set_visible(true);
            agent::window_visible(&mut win.view.app, true);
        }
        win.window.set_minimized(false);
        win.window.focus_window();
        win.view.pace.input();
        win.ask();
    }

    /// The window goes, and the app with it.
    fn close(&mut self, event_loop: &ActiveEventLoop) {
        self.end();
        event_loop.exit();
    }

    /// The end of the window's app: the open instance stops on its machine (waited for as the app leaves), and the Agent
    /// writes what it holds and ends the commands it runs.
    fn end(&mut self) {
        self.tray = None;
        tray::leaving();
        if let Some(mut win) = self.win.take() {
            let ours = conn::ours(&win.view.app);
            win.view.app.close_instance(ours);
            win.window.set_visible(false);
            agent::leave(&mut win.view.app);
        }
    }

    fn redraw(&mut self) {
        let Some(win) = self.win.as_mut().filter(|win| !win.hidden) else {
            return;
        };
        // (one the window system asks for, a new size, a surface that had nothing to draw on: drawn whatever it shows)
        if !std::mem::take(&mut win.asked) || win.surface_stale || win.blocked.is_some() {
            win.view.looks = None;
        }
        #[cfg(target_os = "macos")]
        win.with_views();
        // The surface first, as a rule: that waits for the display, and the frame then starts from the latest input.
        // After a frame that showed nothing new, the frame first: this one may not either, and then nothing is drawn.
        let mut surface = None;
        if win.view.looks.is_none() || !win.view.pace.same() {
            surface = win.acquire();
            if surface.is_none() {
                return;
            }
        }
        #[cfg(all(debug_assertions, target_os = "macos"))]
        let began = Instant::now();
        place_lights(&win.window);
        let outcome = win.view.frame(&mut win.text, &mut self.clipboard);
        if let Some(looks) = outcome.new.or(win.view.looks.filter(|_| surface.is_some())) {
            let Some(surface) = surface.or_else(|| win.acquire()) else {
                return;
            };
            win.draw(&surface, looks);
            win.taken = looks.pixels;
            win.window.pre_present_notify();
            win.show(Some(surface));
            #[cfg(all(debug_assertions, target_os = "macos"))]
            if let Some(probe) = &mut self.dev_resize {
                probe.frame(&mut win.view.app, began);
            }
        } else {
            win.show(None);
        }
        // (a pinch zooms for the one frame it arrives in; after it, Command or Control held says)
        win.view.input.zoom_modifier = self.modifiers.super_key() || self.modifiers.control_key();
        win.window.set_cursor(if outcome.resize != 0 { resize_icon(outcome.resize) } else { cursor_icon(outcome.cursor) });
        if outcome.ime_roman != win.roman.0 {
            win.roman.0 = outcome.ime_roman;
            // (macOS: an input source of Latin letters while it lasts; elsewhere no composing)
            #[cfg(target_os = "macos")]
            if let Some(view) = ns_view(&win.window) {
                mac::roman_only(view, outcome.ime_roman, &mut win.roman.1);
            }
            #[cfg(not(target_os = "macos"))]
            win.window.set_ime_allowed(!outcome.ime_roman);
        }
        if let Some(area) = outcome.ime_area {
            let scale = win.view.scale as f64;
            win.window.set_ime_cursor_area(PhysicalPosition::new(area.x as f64 * scale, area.y as f64 * scale), PhysicalSize::new(area.w as f64 * scale, area.h as f64 * scale));
        }
        if win.view.pace.due(Instant::now()) {
            win.ask();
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
        // (held, it takes hold of the picture under a painter)
        if event.logical_key == WKey::Named(NamedKey::Space) && !event.repeat {
            ui::set_space(event.state == ElementState::Pressed && !fluent::el::text_input_focused());
            win.view.pace.input();
            win.ask();
        }
        if event.state != ElementState::Pressed {
            return;
        }
        let cmd = if cfg!(target_os = "macos") { self.modifiers.super_key() } else { self.modifiers.control_key() };
        // (the Agent's page has keys of its own)
        if win.view.on_agent() {
            agent_key(win, &event, self.modifiers, cmd);
            return;
        }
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
            // (a painter's tools have letters)
            WKey::Character(s) if win.view.app.graph.editor.is_some() && !fluent::el::text_input_focused() => s.chars().next().map(|c| Key::Char(c.to_ascii_lowercase())),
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
        win.view.pace.input();
        if win.view.pace.due(Instant::now()) {
            win.ask();
        }
    }
}

/// A key on the Agent's page: F keys, Control's chords, plain letters as keys too (a
/// shortcut can be one); a terminal with the keyboard takes Option as Meta, and its letters as text only.
fn agent_key(win: &mut Win, event: &winit::event::KeyEvent, m: winit::keyboard::ModifiersState, cmd: bool) {
    let (ctrl, alt) = (m.control_key(), m.alt_key());
    let focus = win.view.mem.focus;
    let terminal = win.view.app.agent.app.as_deref_mut().is_some_and(|a| agent_page::root::is_terminal_focus(a, focus));
    let meta = alt && terminal;
    let plain = event.key_without_modifiers();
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
        WKey::Named(NamedKey::PageUp) => Some(Key::PageUp),
        WKey::Named(NamedKey::PageDown) => Some(Key::PageDown),
        WKey::Named(NamedKey::Escape) => Some(Key::Escape),
        WKey::Named(NamedKey::Tab) => Some(Key::Tab),
        WKey::Named(f @ (NamedKey::F1 | NamedKey::F2 | NamedKey::F3 | NamedKey::F4 | NamedKey::F5 | NamedKey::F6 | NamedKey::F7 | NamedKey::F8 | NamedKey::F9 | NamedKey::F10 | NamedKey::F11 | NamedKey::F12)) => {
            let all = [NamedKey::F1, NamedKey::F2, NamedKey::F3, NamedKey::F4, NamedKey::F5, NamedKey::F6, NamedKey::F7, NamedKey::F8, NamedKey::F9, NamedKey::F10, NamedKey::F11, NamedKey::F12];
            all.iter().position(|k| k == f).map(|i| Key::F(i as u8 + 1))
        }
        WKey::Named(NamedKey::Space) if cmd || ctrl || meta || !terminal => Some(Key::Char(' ')),
        WKey::Character(s) if cmd || ctrl => s.chars().next().map(|c| Key::Char(c.to_ascii_lowercase())),
        WKey::Character(_) if meta => match &plain {
            WKey::Character(s) => s.chars().next().map(Key::Char),
            _ => None,
        },
        WKey::Character(s) if !terminal => match (&plain, alt) {
            (WKey::Character(p), true) => p.chars().next().map(Key::Char),
            _ => s.chars().next().map(Key::Char),
        },
        _ => None,
    };
    if let Some(key) = key {
        win.view.input.keys.push(KeyPress { key, shift: m.shift_key(), cmd, alt, ctrl });
    }
    if !cmd
        && !ctrl
        && !(meta && matches!(event.logical_key, WKey::Character(_) | WKey::Named(NamedKey::Space)))
        && let Some(text) = &event.text
    {
        win.view.input.text.push_str(text);
    }
    win.view.pace.input();
    if win.view.pace.due(Instant::now()) {
        win.ask();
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
            return;
        }
        #[cfg(all(debug_assertions, target_os = "macos"))]
        if let Ok(steps) = std::env::var("KORAT_DEV_TRAY") {
            let proxy = self.proxy.clone();
            std::thread::spawn(move || {
                for step in steps.split(',').map(str::to_owned) {
                    std::thread::sleep(Duration::from_secs(3));
                    let _ = proxy.send_event(UserEvent::DevTray(step));
                }
            });
        }
        let proxy = self.proxy.clone();
        self.tray = tray::Tray::new(move |what| {
            let _ = proxy.send_event(UserEvent::Asked(what));
        });
    }

    fn user_event(&mut self, _event_loop: &ActiveEventLoop, event: UserEvent) {
        match event {
            #[cfg(all(debug_assertions, target_os = "macos"))]
            UserEvent::DevIme(step) => {
                let Some(view) = self.win.as_ref().and_then(|win| ns_view(&win.window)) else { return };
                match step {
                    DevIme::Select(source) => {
                        self.dev_ime_before = mac::dev::input_source(view);
                        eprintln!("dev-ime: input source {:?} -> {source}", self.dev_ime_before);
                        mac::dev::select_input_source(view, &source);
                    }
                    DevIme::Roman(on) => {
                        let mut before = self.win.as_ref().and_then(|w| w.roman.1.clone());
                        mac::roman_only(view, on, &mut before);
                        if let Some(w) = self.win.as_mut() {
                            w.roman.1 = before;
                        }
                        eprintln!("dev-ime: latin only {on}, input source {:?}", mac::dev::input_source(view));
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
            #[cfg(all(debug_assertions, target_os = "macos"))]
            UserEvent::DevResize(step) => {
                if let (Some(win), Some(probe)) = (self.win.as_mut(), self.dev_resize.as_mut()) {
                    probe.step(step, &win.window, &mut win.view.app);
                    win.view.pace.work(Instant::now());
                }
                if matches!(step, dev_resize::Step::Done) {
                    self.close(_event_loop);
                }
            }
            UserEvent::Wake => {
                if let Some(win) = self.win.as_mut() {
                    if win.hidden || win.covered || win.blocked.is_some() {
                        // (nothing to draw on: its work runs, and is on screen once there is)
                        win.unseen();
                    } else {
                        // (a frame now, or from `about_to_wait` when the last one is old enough)
                        win.view.pace.work(Instant::now());
                    }
                }
            }
            #[cfg(all(debug_assertions, target_os = "macos"))]
            UserEvent::DevTray(step) => {
                if step == "close" {
                    self.hide(_event_loop);
                } else if let Some(tray) = &self.tray {
                    tray.press(step == "quit");
                }
                let seen = self.win.as_ref().map(|w| (w.hidden, w.window.is_visible()));
                eprintln!("dev-tray: after {step}: (closed, visible) {seen:?}");
            }
            UserEvent::Asked(tray::Ask::Show) => self.show(),
            UserEvent::Asked(tray::Ask::Quit) => self.close(_event_loop),
            UserEvent::Quiet => {
                if let Some(win) = self.win.as_mut()
                    && agent::between_frames(&mut win.view.app)
                    && !win.hidden
                    && !win.covered
                    && win.blocked.is_none()
                {
                    win.view.pace.work(Instant::now());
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
            self.hide(event_loop);
            return;
        }
        let Some(state) = self.win.as_mut() else {
            return;
        };
        // (a new size, the focus, a theme: AppKit lays the title bar out again, its buttons with it)
        if matches!(event, WindowEvent::Resized(_) | WindowEvent::Focused(_) | WindowEvent::ThemeChanged(_) | WindowEvent::ScaleFactorChanged { .. }) {
            place_lights(&state.window);
        }
        let input = &mut state.view.input;
        let scale = state.view.scale;
        match event {
            WindowEvent::Resized(size) => {
                state.config.width = size.width.max(1);
                state.config.height = size.height.max(1);
                state.surface_stale = true;
                state.view.size_px = (state.config.width, state.config.height);
            }
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => state.view.scale = scale_factor as f32,
            WindowEvent::ThemeChanged(theme) => state.view.app.system_dark = theme == winit::window::Theme::Dark,
            #[cfg(target_os = "macos")]
            WindowEvent::Moved(_) => {
                if let Some(sheet) = &mut state.sheet {
                    sheet.refresh = None;
                }
                return;
            }
            WindowEvent::Occluded(true) if draws_unseen() => return,
            WindowEvent::Occluded(true) => {
                state.covered = true;
                state.view.pace.hidden();
                agent::window_visible(&mut state.view.app, false);
                return;
            }
            WindowEvent::Occluded(false) => agent::window_visible(&mut state.view.app, true),
            // (a window at the back shows no caret, and blinks none)
            WindowEvent::Focused(key) => {
                fluent::el::set_window_key(key);
                // (let go of elsewhere, it says nothing here)
                ui::set_space(false);
                if key {
                    // (it may have been changed while another window was in front)
                    follow_motion();
                    agent::window_refocused(&mut state.view.app);
                }
            }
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
            WindowEvent::CursorMoved { position, .. } => {
                let p = (position.x as f32 / scale, position.y as f32 / scale);
                // (the Agent's page: the last tree painted again where the pointer is, not the views)
                if state.view.on_agent() && !state.view.input.down {
                    state.view.pointer_moved(p);
                    (state.covered, state.blocked) = (false, None);
                    if state.view.pace.due(Instant::now()) {
                        state.ask();
                    }
                    return;
                }
                // (over the same thing on the canvas: nothing to draw)
                if !state.view.pointer_moved(p) {
                    return;
                }
            }
            WindowEvent::CursorLeft { .. } => input.pointer = None,
            WindowEvent::MouseInput { state: button_state, button, .. } => match (button, button_state) {
                (MouseButton::Left, ElementState::Pressed) => {
                    let double = input.second_press(Instant::now());
                    // (the title bar's empty stretches move the window; a double click there zooms it, as macOS does. What is under
                    // the press itself: nothing says where the pointer went while another app was in front, and this may be the
                    // press that brings the window back)
                    if input.pointer.is_some_and(|(x, y)| fluent::el::drags_window_at(x, y)) {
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
                (MouseButton::Right, ElementState::Released) => input.right_released = true,
                (MouseButton::Middle, ElementState::Pressed) => input.middle_pressed = true,
                (MouseButton::Middle, ElementState::Released) => input.middle_released = true,
                _ => {}
            },
            WindowEvent::MouseWheel { delta, phase, .. } => {
                // (what a trackpad still sends of its own once the fingers are up belongs to what they did)
                input.scroll_began |= phase == TouchPhase::Started && !coasting();
                match delta {
                    MouseScrollDelta::LineDelta(x, y) => {
                        input.scroll += y * fluent::ui::WHEEL_LINE;
                        input.scroll_x += x * fluent::ui::WHEEL_LINE;
                        input.scroll_is_pixels = false;
                    }
                    MouseScrollDelta::PixelDelta(p) => {
                        input.scroll += p.y as f32 / scale;
                        input.scroll_x += p.x as f32 / scale;
                        input.scroll_is_pixels = true;
                    }
                }
            }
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
                #[cfg(target_os = "macos")]
                if let Some(at) = ns_view(&state.window).and_then(mac::pointer) {
                    input.pointer = Some(at);
                }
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
        // (closed: there is nothing to draw for)
        if state.hidden {
            return;
        }
        // (a window that gets input can be seen, whatever was said last)
        (state.covered, state.blocked) = (false, None);
        state.view.pace.input();
        if state.view.pace.due(Instant::now()) {
            state.ask();
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        let now = Instant::now();
        // (an update is in place: the app leaves, as when its window is closed, and the new one opens)
        if self.win.as_ref().is_some_and(|win| win.view.app.update.leaving) {
            self.close(event_loop);
        }
        if self.win.as_ref().is_some_and(|win| win.hiding) {
            // (out of full screen by now?)
            self.hide(event_loop);
            if self.win.as_ref().is_some_and(|win| win.hiding) {
                event_loop.set_control_flow(ControlFlow::WaitUntil(now + Duration::from_millis(50)));
                return;
            }
        }
        let Some(win) = self.win.as_mut().filter(|win| !win.hidden) else {
            event_loop.set_control_flow(ControlFlow::Wait);
            return;
        };
        if win.view.pace.due(now) {
            if win.blocked.is_some() {
                self.redraw();
            } else if draws_unseen() {
                win.asked = true;
                self.redraw();
            } else {
                win.ask();
            }
        }
        match self.win.as_ref().and_then(|w| w.view.pace.next()) {
            Some(when) if when <= Instant::now() => event_loop.set_control_flow(ControlFlow::Poll),
            Some(when) => event_loop.set_control_flow(ControlFlow::WaitUntil(when)),
            None => event_loop.set_control_flow(ControlFlow::Wait),
        }
    }

    fn exiting(&mut self, _: &ActiveEventLoop) {
        // (quitting ends the app as closing the window does)
        self.end();
        app::flush_writes();
        conn::finish_stops(conn::LEAVING);
        machine::end_masters();
    }
}

/// Debug builds with `KORAT_DEV_DRAW_UNSEEN` set: the window draws, from the event loop, while the window system says it
/// can't be seen. A check driven in the background, the window on a desktop Space of its own, sees every frame (AppKit
/// asks a window there for none).
fn draws_unseen() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    cfg!(debug_assertions) && *ON.get_or_init(|| std::env::var_os("KORAT_DEV_DRAW_UNSEEN").is_some())
}

fn run_windowed(args: Args) -> Result<(), String> {
    let event_loop = EventLoop::<UserEvent>::with_user_event().build().map_err(|e| e.to_string())?;
    let proxy = event_loop.create_proxy();
    let asked = event_loop.create_proxy();
    if !args.flag("--demo") && tray::already_open(&app::data_dir(), move || drop(asked.send_event(UserEvent::Asked(tray::Ask::Show)))) {
        return Ok(());
    }
    outputs::clear_temp(&app::data_dir());
    media::start(&app::data_dir());
    update::clean(&app::data_dir());
    // (backends of deleted instances that were still in use then)
    #[cfg(windows)]
    std::thread::spawn(|| local::sweep(&Default::default()));
    let mut shell = Shell {
        args,
        proxy,
        win: None,
        tray: None,
        modifiers: ModifiersState::empty(),
        clipboard: SystemClipboard(arboard::Clipboard::new().ok()),
        error: None,
        #[cfg(all(debug_assertions, target_os = "macos"))]
        dev_ime_before: None,
        #[cfg(all(debug_assertions, target_os = "macos"))]
        dev_resize: None,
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
            "korat [--theme system|light|dark] [--lang CODE] [--update]\nkorat --headless (--demo SCENE | --live (--run-graph [--instance NAME] | --instance NAME | --setup HOST [--name NAME] [--version V])) [--shot PNG | --bench SECONDS [--hz N] [--input hover|pan|zoom|scroll|views] [--gpu]] [--size WxH] [--scale F] [--frames N] [--wait SECONDS] [--data DIR] [--stop-after]\nkorat ... [--agent | --agent-scene NAME]"
        );
        return;
    }
    #[cfg(debug_assertions)]
    if let Some(code) = args.value("--words") {
        match i18n::write_words(code, args.value("--to").map(std::path::Path::new)) {
            Ok(said) => println!("{said}"),
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1);
            }
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::view::THEME_FADE;
    use crate::app::{Dialog, Place, SettingsTab};
    use crate::media::Side;
    use fluent::el::{hash_key, rect_of, window_size};
    use fluent::ui::Rect;

    /// The app in a window nobody sees, worked by its pointer and keys.
    struct Hand {
        view: View,
        text: TextCtx,
        clipboard: SystemClipboard,
    }

    impl Hand {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("korat-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            let mut app = App::new(dir, Arc::new(|| {}));
            app.demo = true;
            // (it presses what a press before has just brought up)
            fluent::set_reduced_motion(true);
            let mut hand = Hand { view: View::new(app, 1.0, (1440, 920)), text: TextCtx::new(1.0), clipboard: SystemClipboard(None) };
            hand.frames();
            hand
        }

        fn frames(&mut self) {
            for _ in 0..3 {
                self.view.pace.hidden();
                self.view.frame(&mut self.text, &mut self.clipboard);
            }
        }

        fn click_at(&mut self, p: (f32, f32)) {
            self.view.input.pointer = Some(p);
            self.frames();
            (self.view.input.down, self.view.input.pressed) = (true, true);
            self.view.frame(&mut self.text, &mut self.clipboard);
            (self.view.input.down, self.view.input.released) = (false, true);
            self.frames();
        }

        #[track_caller]
        fn click(&mut self, r: Option<Rect>) {
            let r = r.expect("it is on the page");
            self.click_at((r.x + r.w * 0.5, r.y + r.h * 0.5));
        }

        /// Pressed at one place, let go at another (`half` hears what is on the page while it is held there).
        fn drag(&mut self, from: (f32, f32), to: (f32, f32), half: impl FnOnce(&App)) {
            self.view.input.pointer = Some(from);
            self.frames();
            (self.view.input.down, self.view.input.pressed) = (true, true);
            self.view.frame(&mut self.text, &mut self.clipboard);
            for k in 1..=8 {
                let at = k as f32 / 8.0;
                self.view.input.pointer = Some((from.0 + (to.0 - from.0) * at, from.1 + (to.1 - from.1) * at));
                self.view.pace.hidden();
                self.view.frame(&mut self.text, &mut self.clipboard);
            }
            self.frames();
            half(&self.view.app);
            (self.view.input.down, self.view.input.released) = (false, true);
            self.frames();
        }

        /// Pressed as the window hears it, soon after the press before: a double click if it is at the same place.
        fn press_soon(&mut self, at: (f32, f32)) {
            self.view.input.pointer = Some(at);
            self.view.input.double_click = self.view.input.second_press(Instant::now());
            (self.view.input.down, self.view.input.pressed) = (true, true);
            self.view.frame(&mut self.text, &mut self.clipboard);
        }

        /// The button still down, the pointer goes to `to`; let go there.
        fn pull(&mut self, to: (f32, f32)) {
            self.view.input.pointer = Some(to);
            self.frames();
            (self.view.input.down, self.view.input.released) = (false, true);
            self.frames();
        }

        /// The `index`th of a dropdown's choices (fluent's `select`: its menu's rows are 30 high under a 4 high top).
        #[track_caller]
        fn choose(&mut self, key: impl std::hash::Hash, index: usize) {
            let anchor = hash_key(("select", hash_key(key)));
            self.click(rect_of(anchor));
            let menu = rect_of(("select-panel", anchor)).expect("its menu is open");
            self.click_at((menu.x + 20.0, menu.y + 4.0 + 30.0 * index as f32 + 15.0));
        }

        /// The same with another button of the mouse.
        fn drag_with(&mut self, button: fluent::el::MouseKey, from: (f32, f32), to: (f32, f32)) {
            use fluent::el::MouseKey;
            self.view.input.pointer = Some(from);
            self.frames();
            let input = &mut self.view.input;
            *(if button == MouseKey::Right { &mut input.right_pressed } else { &mut input.middle_pressed }) = true;
            self.view.frame(&mut self.text, &mut self.clipboard);
            for k in 1..=4 {
                let at = k as f32 / 4.0;
                self.view.input.pointer = Some((from.0 + (to.0 - from.0) * at, from.1 + (to.1 - from.1) * at));
                self.frames();
            }
            let input = &mut self.view.input;
            *(if button == MouseKey::Right { &mut input.right_released } else { &mut input.middle_released }) = true;
            self.frames();
        }

        /// The wheel over `at`, `notches` up.
        fn wheel(&mut self, at: (f32, f32), notches: f32) {
            self.view.input.pointer = Some(at);
            self.frames();
            (self.view.input.scroll, self.view.input.scroll_is_pixels) = (notches * fluent::ui::WHEEL_NOTCH, false);
            self.frames();
        }

        fn key(&mut self, key: Key, cmd: bool, shift: bool) {
            self.view.input.keys.push(KeyPress { key, cmd, shift, alt: false, ctrl: false });
            self.frames();
        }

        fn command(&mut self, letter: char) {
            self.view.input.keys.push(KeyPress { key: Key::Char(letter), cmd: true, shift: false, alt: false, ctrl: false });
            self.frames();
        }

        /// The format in the dialog of one of the user's own providers.
        fn media_draft_protocol(&self) -> String {
            self.view.app.media_desk.draft.as_ref().map(|d| d.protocol.clone()).unwrap_or_default()
        }

        /// Typed into what has the keyboard.
        fn type_in(&mut self, words: &str) {
            self.view.input.text = words.to_owned();
            self.frames();
        }

        /// Typed into what has the keyboard, then Enter.
        fn enter(&mut self, words: &str) {
            self.view.input.text = words.to_owned();
            self.frames();
            self.view.input.keys.push(KeyPress { key: Key::Enter, cmd: false, shift: false, alt: false, ctrl: false });
            self.frames();
        }
    }

    /// A node clicked and the ground dragged at once: the view moves, however soon it was, and so does it on the next pull from the
    /// same place. Two clicks at one place are a double click still.
    #[test]
    fn the_view_is_dragged_right_after_a_click_on_a_node() {
        use crate::graph::{Op, geom};
        let mut hand = Hand::new("click-then-drag");
        crate::demo::load(&mut hand.view.app, "graph-shelf-0").unwrap();
        let g = &mut hand.view.app.graph;
        (g.nodes, g.wires, g.pan, g.zoom) = (Vec::new(), Vec::new(), (100.0, 100.0), 1.0);
        let id = g.add(Op::AdjustColor, 300.0, 100.0);
        hand.frames();
        let r = rect_of(ui::GRAPH_CANVAS).unwrap();
        let gm = geom(hand.view.app.graph.node(id).unwrap());
        let title = (r.x + 100.0 + gm.x + gm.w * 0.5, r.y + 100.0 + gm.y + 12.0);
        let ground = (r.x + 100.0 + gm.x + gm.w + 200.0, r.y + 100.0 + gm.y + 200.0);
        hand.press_soon(title);
        hand.pull(title);
        assert_eq!(hand.view.app.graph.selected(), Some(id));
        hand.press_soon(ground);
        hand.pull((ground.0 + 60.0, ground.1 - 40.0));
        assert_eq!((hand.view.app.graph.pan, hand.view.app.graph.selected()), ((160.0, 60.0), Some(id)), "dragged, the node still selected");
        // (pulled again and again from about the same place, as one goes a long way)
        hand.press_soon((ground.0 + 2.0, ground.1));
        hand.pull((ground.0 + 32.0, ground.1));
        assert_eq!(hand.view.app.graph.pan, (190.0, 60.0));
        let title = (title.0 + 90.0, title.1 - 40.0);
        for _ in 0..2 {
            hand.press_soon(title);
            hand.pull(title);
        }
        assert_eq!(hand.view.app.graph.typing, Some((id, "", 0)), "two clicks on its title: its name is typed");
    }

    /// The menu of what is under the pointer, by the right button.
    fn right_click(hand: &mut Hand, p: (f32, f32)) {
        hand.view.input.pointer = Some(p);
        hand.frames();
        hand.view.input.right_pressed = true;
        hand.view.frame(&mut hand.text, &mut hand.clipboard);
        hand.view.input.right_released = true;
        hand.frames();
    }

    /// Several nodes selected: the bar over them does what it says, and what is pressed on it is not for the canvas under it.
    #[test]
    fn the_bar_over_what_is_selected_works() {
        use crate::graph::{Op, geom};
        let mut hand = Hand::new("sel-bar");
        crate::demo::load(&mut hand.view.app, "graph-shelf-0").unwrap();
        let g = &mut hand.view.app.graph;
        (g.nodes, g.wires, g.pan, g.zoom) = (Vec::new(), Vec::new(), (100.0, 200.0), 1.0);
        let (a, b, c) = (g.add(Op::LoadImage, 0.0, 0.0), g.add(Op::AdjustColor, 330.0, 24.0), g.add(Op::Preview, 640.0, -30.0));
        g.connect(a, 0, b, 0).unwrap();
        g.connect(b, 0, c, 0).unwrap();
        g.sel = vec![b];
        hand.frames();
        let at = |hand: &Hand, id: u64| { let gm = geom(hand.view.app.graph.node(id).unwrap()); (gm.x, gm.y) };
        assert!(rect_of("korat-sel-bar").is_none(), "one alone has no bar");
        hand.view.app.graph.sel = vec![a, b, c];
        hand.frames();
        let bar = rect_of("korat-sel-bar").expect("the bar");
        let canvas = rect_of(ui::GRAPH_CANVAS).unwrap();
        let sel = hand.view.app.graph.sel_rect().unwrap();
        // over the middle of what is selected
        assert!((bar.x + bar.w * 0.5 - (canvas.x + 100.0 + sel.x + sel.w * 0.5)).abs() <= 1.0 && bar.bottom() < canvas.y + 200.0 + sel.y, "{bar:?}");
        // bypassed, and back; the double press is not the canvas's
        for on in [true, false] {
            hand.click(rect_of("korat-sel-bypass"));
            assert_eq!(hand.view.app.graph.nodes.iter().map(|n| n.bypassed).collect::<Vec<_>>(), [on; 3]);
        }
        hand.view.app.graph.press = (canvas.x + 150.0, canvas.y + 212.0);
        let r = rect_of("korat-sel-bypass").unwrap();
        for _ in 0..2 {
            hand.press_soon((r.x + 14.0, r.y + 14.0));
            hand.pull((r.x + 14.0, r.y + 14.0));
        }
        assert_eq!((hand.view.app.graph.typing, hand.view.app.graph.sel.len()), (None, 3));
        // lined up at the top, by the panel of the ways
        hand.click(rect_of("korat-sel-align"));
        hand.click(rect_of(("korat-sel-way", crate::graph::Arrange::Top)));
        assert_eq!([a, b, c].map(|id| at(&hand, id).1), [-30.0; 3]);
        hand.key(Key::Escape, false, false);
        // tidied, then further apart by the slider: a pull of it is one step to undo
        hand.click(rect_of("korat-sel-tidy"));
        let steps = hand.view.app.graph.history.steps_for_tests();
        let line = rect_of("korat-sel-gap").expect("the slider");
        hand.drag((line.x + 20.0, line.y + 10.0), (line.x + line.w * 0.5, line.y + 10.0), |_| {});
        assert_eq!(at(&hand, b).0, at(&hand, a).0 + geom(hand.view.app.graph.node(a).unwrap()).w + 60.0);
        assert_eq!(hand.view.app.graph.history.steps_for_tests(), steps + 1);
        hand.click(rect_of("korat-sel-tidy"));
        assert!(rect_of("korat-sel-gap").is_none(), "the slider goes as it came");
        // run: only what is selected makes an output
        assert!(rect_of("korat-sel-run").is_some());
        hand.view.app.graph.sel = vec![a, b];
        hand.frames();
        assert!(rect_of("korat-sel-run").is_none(), "no output node selected, no run");
        // its menu, and deleted
        hand.click(rect_of("korat-sel-more"));
        assert!(hand.view.app.graph.menu.is_some());
        hand.key(Key::Escape, false, false);
        // ⌘B by the keys
        hand.command('b');
        assert_eq!(hand.view.app.graph.nodes.iter().filter(|n| n.bypassed).count(), 2);
        hand.click(rect_of("korat-sel-delete"));
        assert_eq!((hand.view.app.graph.nodes.len(), rect_of("korat-sel-bar")), (1, None));
    }

    /// The queue's panel: folded it is a number in the bar, Run opens it, each run has a stop of its own, one that made something opens it and one that failed what
    /// was said.
    #[test]
    fn the_queue_has_a_stop_for_each_run_and_opens_what_came_of_them() {
        use crate::app::ViewTarget;
        use ui::queue::PANEL;
        let mut hand = Hand::new("queue");
        crate::demo::load(&mut hand.view.app, "graph-queue-folded").unwrap();
        hand.frames();
        let tab = hand.view.app.graph.tab;
        let line = move |no: u64| rect_of(("korat-queue-row", tab, no));
        let stop = move |no: u64| rect_of(("korat-queue-stop", tab, no));
        assert!(rect_of(PANEL).is_none() && rect_of("korat-stop").is_none());
        assert_eq!(ui::queue::active(&hand.view.app), 3);
        hand.click(rect_of("korat-queue-chip"));
        assert!((1..=6).all(|no| line(no).is_some()), "every run is in it");
        assert!((1..=6).all(|no| stop(no).is_some() == (no > 3)), "what is over has no stop");
        // what runs, what waits, then what ended last
        let mut order: Vec<u64> = (1..=6).collect();
        order.sort_by(|a, b| line(*a).unwrap().y.total_cmp(&line(*b).unwrap().y));
        assert_eq!(order, [4, 5, 6, 3, 2, 1]);
        // one that waits is taken out, the others stay; then the one under way is stopped, the last one waiting gone before
        hand.click(stop(5));
        assert_eq!((hand.view.app.graph.run.as_ref().map(|r| r.no), hand.view.app.graph.queue.iter().map(|q| q.no).collect::<Vec<_>>()), (Some(4), vec![6]));
        hand.click(stop(6));
        hand.click(stop(4));
        let g = &hand.view.app.graph;
        assert!(g.run.is_none() && g.queue.is_empty() && g.done[0].no == 4 && g.done[0].stopped && g.done[0].wrong.is_none());
        assert_eq!(ui::queue::active(&hand.view.app), 0);
        // one that was stopped opens nothing; one that failed opens all that was said, and leads to its node
        hand.click(line(2));
        assert_eq!((hand.view.app.dialog, hand.view.app.viewer.is_none()), (None, true));
        hand.click(line(3));
        assert_eq!(hand.view.app.dialog, Some(Dialog::RunError));
        let node = hand.view.app.failed.as_ref().unwrap().1.node;
        hand.view.app.graph.sel.clear();
        hand.click(rect_of("korat-run-error-node"));
        assert_eq!((hand.view.app.dialog, hand.view.app.graph.sel.clone(), hand.view.app.failed.is_none()), (None, vec![node], true));
        // one that made something opens its files, one after the other
        let wait = |hand: &mut Hand, old: &Option<ViewTarget>| {
            for _ in 0..500 {
                hand.view.app.tick();
                hand.frames();
                if hand.view.app.viewer != *old {
                    return hand.view.app.viewer.clone();
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            panic!("nothing was shown")
        };
        let jobs = hand.view.app.jobs.len();
        hand.click(line(1));
        let first = wait(&mut hand, &None);
        let shown = |hand: &Hand, t: &Option<ViewTarget>| match t {
            Some(ViewTarget::Job(j)) => hand.view.app.jobs[j].file.clone().unwrap().file_name().unwrap().to_string_lossy().into_owned(),
            _ => panic!("{t:?}"),
        };
        assert_eq!(shown(&hand, &first), "queue-0.png");
        hand.key(Key::Right, false, false);
        let second = wait(&mut hand, &first);
        assert_eq!((shown(&hand, &second).as_str(), hand.view.app.jobs.len()), ("queue-1.png", jobs + 1), "one at a time is kept");
        hand.key(Key::Right, false, false);
        assert_eq!(hand.view.app.viewer, second, "it was the last");
        hand.key(Key::Escape, false, false);
        assert_eq!((hand.view.app.viewer.is_none(), hand.view.app.viewing.is_none(), hand.view.app.jobs.len()), (true, true, jobs));
        // what is over is cleared; folded; Run opens it
        hand.click(rect_of("korat-queue-forget"));
        assert!(hand.view.app.graph.done.is_empty() && line(1).is_none());
        hand.click(rect_of("korat-queue-fold"));
        assert!(rect_of(PANEL).is_none());
        hand.click(rect_of("korat-run"));
        assert!(rect_of(PANEL).is_some(), "{:?}", hand.view.app.graph.note);
        let g = &hand.view.app.graph;
        assert_eq!(g.queue.len() + usize::from(g.run.is_some()) + g.done.len(), g.batch as usize);
    }

    /// The side panel has the saved workflows alone, each with its menu; the last tab closed goes to the page of its instance.
    /// The instances' page with three of them, the first open.
    fn instances_page(name: &str) -> Hand {
        let mut hand = Hand::new(name);
        for (id, name) in [(1, "a"), (2, "b"), (3, "c")] {
            let conn = conn::ConnSettings { host: "box".into(), name: name.into(), ..Default::default() };
            hand.view.app.saved.instances.push(app::Instance { id, name: name.into(), conn, ..Default::default() });
        }
        hand.view.app.saved.next_id = 10;
        hand.view.app.open = Some(1);
        (hand.view.app.home, hand.view.app.place) = (true, Place::Instances);
        hand.frames();
        hand
    }

    #[test]
    fn plugin_store_opens_details_only_when_clicked() {
        let mut hand = Hand::new("plugin-store");
        crate::demo::load(&mut hand.view.app, "plugins-official").unwrap();
        hand.frames();
        let card = || rect_of(("korat-plugins-line", "picture-and-video-model-executor".to_owned()));
        assert!(rect_of("store-detail").is_none());
        hand.click(card());
        let detail = rect_of("store-detail").unwrap();
        let install = rect_of(("store-install", "picture-and-video-model-executor".to_owned())).unwrap();
        assert!(detail.x > card().unwrap().x && install.y > detail.y + 0.8 * detail.h);
        hand.click(rect_of("plugin-back"));
        assert!(rect_of("store-detail").is_none());
        hand.click(rect_of(("store-filter", "tts".to_owned())));
        assert!(card().is_none());
        assert!(rect_of(("korat-plugins-line", "kokoro-model-executor".to_owned())).is_some());
        hand.click(rect_of(("store-filter", "tts".to_owned())));
        assert!(card().is_some());
    }

    #[test]
    fn plugin_pages_share_actions_and_recount_tags_for_the_current_instance() {
        use store::Page;
        let mut hand = Hand::new("plugin-pages");
        crate::demo::load(&mut hand.view.app, "plugins-official-workflow").unwrap();
        hand.frames();
        let card = |name: &str| rect_of(("korat-plugins-line", name.to_owned()));
        let tag = |name: &str| rect_of(("store-filter", name.to_owned()));
        let page = |p| rect_of(("store-page", p));
        assert!(rect_of("store-scope").is_none());
        assert_eq!(tag("audio").unwrap().y, tag("speech").unwrap().y);
        assert!(rect_of(("store-switch", "picture-and-video-model-executor".to_owned())).is_none());
        let update = || rect_of(("store-install", "picture-and-video-model-executor".to_owned()));
        let remove = || rect_of(("korat-plugins-remove", "picture-and-video-model-executor".to_owned()));
        assert_eq!(update().unwrap().y, remove().unwrap().y);
        assert!(remove().unwrap().x > update().unwrap().x);
        hand.click(remove());
        assert!(rect_of("korat-plugins-ask-yes").is_some());
        hand.click(rect_of("korat-plugins-ask-no"));
        hand.choose("store-version", 1);
        hand.click(update());
        assert!(hand.view.app.store.shelf.as_ref().unwrap().busy.is_empty());
        hand.click(rect_of("plugin-back"));
        hand.click(card("picture-and-video-model-executor"));
        let s = hand.view.app.store.shelf.as_ref().unwrap();
        let line = s.catalog(Some(&hand.view.app)).into_iter().find(|l| l.called() == "picture-and-video-model-executor").unwrap();
        assert_eq!(s.choice.edition(&line.versions).unwrap().version, line.versions[0].version);
        assert_eq!(line.licence_for(s.choice.edition(&line.versions)), "Apache-2.0");
        hand.click(rect_of("store-nodes"));
        assert!(rect_of("store-repository").is_none());
        hand.click(rect_of("store-overview"));
        assert!(rect_of("store-repository").is_some());
        hand.click(page(Page::Installed));
        assert!(card("kokoro-model-executor").is_none() && card("ace-music-model-executor").is_some());
        hand.click(page(Page::Workflow));
        assert!(card("kokoro-model-executor").is_some() && card("picture-and-video-model-executor").is_some() && card("language-model-executor").is_none());
        hand.click(tag("image"));
        assert!(card("kokoro-model-executor").is_none() && card("picture-and-video-model-executor").is_some());
        hand.click(page(Page::Missing));
        assert!(tag("image").is_none() && tag("tts").is_some());
        assert!(card("picture-and-video-model-executor").is_none() && card("ace-music-model-executor").is_some() && card("kokoro-model-executor").is_some());
        hand.click(rect_of(("store-card-switch", "ace-music-model-executor".to_owned())));
        assert!(rect_of("store-detail").is_none());
        assert_eq!(hand.view.app.store.shelf.as_ref().unwrap().busy, ["ace-music-model-executor"]);
        hand.click(page(Page::Updates));
        assert!(card("picture-and-video-model-executor").is_some() && card("ace-music-model-executor").is_none());
        assert!(tag("image").is_some() && tag("tts").is_none());
        let marker = rect_of(("store-update", "picture-and-video-model-executor".to_owned())).unwrap();
        assert!(marker.x < rect_of(("store-card-switch", "picture-and-video-model-executor".to_owned())).unwrap().x);
        hand.click(Some(marker));
        assert!(rect_of("store-detail").is_some());
        assert_eq!(hand.view.app.store.shelf.as_ref().unwrap().busy, ["ace-music-model-executor"]);
        hand.click(update());
        assert_eq!(hand.view.app.store.shelf.as_ref().unwrap().busy, ["ace-music-model-executor", "picture-and-video-model-executor"]);
    }

    #[test]
    fn preview_space_does_not_depend_on_network_or_image_availability() {
        let mut hand = Hand::new("plugin-preview-layout");
        crate::demo::load(&mut hand.view.app, "plugins-official-offline-detail").unwrap();
        let geometry = || {
            let card = rect_of(("store-preview", "picture-and-video-model-executor".to_owned())).unwrap();
            let detail = rect_of("store-detail-preview").unwrap();
            assert!(card.h > 35. && detail.h > 75.);
            (card.x, card.y, card.w, card.h, detail.x, detail.y, detail.w, detail.h)
        };
        hand.frames();
        let blank = geometry();
        for preview in [
            store::Preview::Owner { avatar: "a".repeat(64), repo: "team/example".into(), platform: "github".into(),
                version: "1.0.0".into(), stars: Some(0), forks: None },
            store::Preview::Readme { image: "b".repeat(64), dark: None },
        ] {
            let shelf = hand.view.app.store.shelf.as_mut().unwrap();
            let offers = shelf.offers.as_mut().unwrap();
            offers.iter_mut().find(|o| o.name == "picture-and-video-model-executor").unwrap().media.preview = preview;
            hand.frames();
            assert_eq!(geometry(), blank);
        }
    }

    #[test]
    fn plugin_install_pickers_follow_the_release_and_reset_on_another_plugin() {
        let mut hand = Hand::new("plugin-pickers");
        let offers = serde_json::json!({"plugins":[
            {"name":"film","version":"2.0.0","versions":[
                {"version":"1.0.0","sha256":"old","sources":["gitlab","codeberg"]},
                {"version":"2.0.0","sha256":"new","sources":["codeberg","github","gitlab"]}
            ]},
            {"name":"voice","version":"1.0.0","versions":[
                {"version":"1.0.0","sha256":"other","sources":["github"]}
            ]}
        ]});
        store::shelf_with(&mut hand.view.app, 1, &serde_json::Value::Null, &offers);
        hand.frames();
        let pick = |hand: &Hand| {
            let s = hand.view.app.store.shelf.as_ref().unwrap();
            let entries = s.offers.as_ref().unwrap();
            let plugin = entries.iter().find(|o| o.name == s.selected).unwrap();
            let edition = s.choice.edition(&plugin.versions).unwrap();
            (edition.version.clone(), s.choice.host(edition).to_owned())
        };
        hand.click(rect_of(("korat-plugins-line", "film".to_owned())));
        assert_eq!(pick(&hand), ("2.0.0".into(), "github".into()));
        hand.choose("store-source", 2);
        hand.choose("store-version", 1);
        assert_eq!(pick(&hand), ("1.0.0".into(), "codeberg".into()));
        hand.click(rect_of(("korat-plugins-line", "voice".to_owned())));
        assert_eq!(pick(&hand), ("1.0.0".into(), "github".into()));
        store::close(&mut hand.view.app);
        store::shelf_with(&mut hand.view.app, 1, &serde_json::Value::Null, &offers);
        hand.frames();
        hand.click(rect_of(("korat-plugins-line", "film".to_owned())));
        assert_eq!(pick(&hand), ("2.0.0".into(), "codeberg".into()));
        assert_eq!(hand.view.app.plugin_choices["film"].version, "1.0.0");
        hand.click(rect_of(("korat-plugins-line", "voice".to_owned())));
        hand.click(rect_of(("store-install", "voice".to_owned())));
        assert_eq!(hand.view.app.store.shelf.as_ref().unwrap().busy, ["voice"]);
    }

    #[test]
    fn the_list_of_instances_is_dragged_into_another_order_and_has_a_menu() {
        let mut hand = instances_page("instances-list");
        let order = |hand: &Hand| hand.view.app.saved.instances.iter().map(|i| i.id).collect::<Vec<_>>();
        let row = |id: u64| rect_of(("korat-inst", id)).expect("in the list");
        let (one, three) = (row(1), row(3));
        assert!(row(2).y > one.y);
        // (past the last one, and no further)
        hand.drag((one.x + 60.0, one.y + 20.0), (one.x + 60.0, three.y + 400.0), |_| {});
        assert_eq!(order(&hand), [2, 3, 1]);
        assert_eq!(hand.view.app.open, Some(1), "it goes on");
        // ---- the other button: what there is to do, closing only for the open one
        let menu = || rect_of("korat-inst-row-menu").map(|r| r.h);
        let shut = |id: u64| rect_of(("korat-inst-off", id));
        let mid = |r: Rect| (r.x + 60.0, r.y + r.h * 0.5);
        right_click(&mut hand, mid(row(2)));
        let two = menu().expect("a menu");
        assert!(shut(2).is_none() && shut(1).is_some());
        hand.click_at((1300.0, 800.0));
        assert!(menu().is_none());
        right_click(&mut hand, mid(row(1)));
        assert!(menu().expect("a menu") > two, "one more row");
        let r = rect_of("korat-inst-row-menu").unwrap();
        hand.click_at((r.x + 40.0, r.y + 4.0 + 45.0));
        assert_eq!(hand.view.app.dialog, Some(Dialog::Plugins));
        store::close(&mut hand.view.app);
        hand.frames();
        right_click(&mut hand, mid(row(1)));
        let r = rect_of("korat-inst-row-menu").unwrap();
        hand.click_at((r.x + 40.0, r.y + 4.0 + 75.0));
        assert_eq!((hand.view.app.dialog, hand.view.app.editing), (Some(Dialog::Instance), Some(1)));
        ui::connect::close(&mut hand.view.app);
        hand.frames();
        // ---- its button closes it, and does not pick or drag the row
        hand.click(rect_of(("korat-inst", 3u64)));
        hand.click(shut(1));
        assert_eq!(hand.view.app.open, None);
        assert!(shut(1).is_none());
        assert_eq!(order(&hand), [2, 3, 1]);
    }

    #[test]
    fn an_instances_details_are_kept_together() {
        let mut hand = instances_page("instance-details");
        hand.click(rect_of(("korat-inst-details", 1u64)));
        let app = &mut hand.view.app;
        let ls = serde_json::json!({"instances": [{"name": "a", "running": true, "config": "/h/instances/a.toml", "version": "1.0.0", "model_dirs": [{"path": "/m", "exists": true}, {"path": "/n", "exists": false}]}]});
        app.setup.probe = Some(Ok(machine::Probe { ls: Some(ls), home: "/h".into(), ..Default::default() }));
        app.setup.model_dirs = vec!["/m".into(), "/n".into()];
        assert!(!machine::unsaved(app) && !machine::restarts(app));
        // ---- a name is this app's alone: nothing starts again for it
        app.draft_name = "new name".into();
        assert!(machine::unsaved(app) && !machine::restarts(app));
        // ---- an option by its switch, in the line too
        hand.click(rect_of(("korat-details-tab", 2u8)));
        hand.click(rect_of(("korat-details-switch", "--listen")));
        assert_eq!(hand.view.app.draft.as_ref().unwrap().args, "--listen");
        assert!(machine::restarts(&hand.view.app));
        hand.click(rect_of(("korat-details-switch", "--listen")));
        assert_eq!(hand.view.app.draft.as_ref().unwrap().args, "");
        hand.click(rect_of(("korat-details-switch", "--enable-cors-header")));
        // ---- one model directory fewer, another one
        hand.click(rect_of(("korat-details-tab", 1u8)));
        hand.click(rect_of(("korat-details-drop-dir", 1usize)));
        assert!(rect_of(("korat-details-drop-dir", 0usize)).is_none(), "the last one stays, to be typed over");
        hand.click(rect_of("korat-details-add-dir"));
        assert_eq!(hand.view.app.setup.model_dir_rows(), ["/m", ""]);
        hand.view.app.setup.set_model_dir(1, "/x".into());
        assert!(machine::restarts(&hand.view.app));
        hand.view.app.setup.model_dirs = vec!["/m".into(), "/n".into()];
        hand.frames();
        hand.click(rect_of("korat-details-save"));
        let i = hand.view.app.instance(1).unwrap();
        assert_eq!((i.name.as_str(), i.conn.args.as_str()), ("new name", "--enable-cors-header"));
        assert!(hand.view.app.dialog.is_none());
    }

    /// The details of an instance changed for real, while it is open: KORAT_LIVE_DIR is a data folder whose first instance is on a
    /// machine, KORAT_LIVE_TO another home there, KORAT_LIVE_DIRS folders there (a colon between two).
    #[test]
    #[ignore = "needs a machine"]
    fn details_change_on_a_machine() {
        let env = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("{k}"));
        let (to, dirs) = (env("KORAT_LIVE_TO"), env("KORAT_LIVE_DIRS").split(':').map(str::to_owned).collect::<Vec<_>>());
        let mut app = App::new(env("KORAT_LIVE_DIR").into(), Arc::new(|| {}));
        nodes::start(&mut app);
        #[track_caller]
        fn until(app: &mut App, what: &str, secs: u64, done: impl Fn(&App) -> bool) {
            let t = Instant::now();
            while !done(app) {
                app.tick();
                assert!(t.elapsed() < Duration::from_secs(secs), "{what}: {:?}, {:?}", app.conn.link, app.setup.error);
                std::thread::sleep(Duration::from_millis(30));
            }
            eprintln!("{what}: {:.1} s", t.elapsed().as_secs_f32());
        }
        let online = |app: &App| app.conn.link == conn::Link::Online;
        let id = app.saved.instances[0].id;
        instances::open(&mut app, id);
        until(&mut app, "open", 60, online);
        assert!(conn::ours(&app));
        let looked = |app: &App| !app.setup.busy && matches!(app.setup.probe, Some(Ok(_)));
        // ---- what cannot be: said, and it goes on as it was
        ui::connect::open_details(&mut app, id);
        until(&mut app, "looked at", 60, looked);
        app.setup.model_dirs = vec!["/no/such/folder".into()];
        assert!(machine::restarts(&app));
        machine::save(&mut app);
        until(&mut app, "refused", 60, |app| !app.setup.busy && app.setup.error.is_some());
        assert!(online(&app) && app.dialog == Some(Dialog::Instance));
        ui::connect::close(&mut app);
        // ---- all of it at once
        ui::connect::open_details(&mut app, id);
        until(&mut app, "looked at", 60, looked);
        app.draft_name = "moved".into();
        app.setup.model_dirs = dirs.clone();
        if let Some(d) = app.draft.as_mut() {
            (d.home, d.args) = (to.clone(), "--disable-metadata --cache-lru 2".into());
        }
        machine::save(&mut app);
        until(&mut app, "changed", 120, |app| app.dialog.is_none());
        until(&mut app, "open again", 60, online);
        let i = app.instance(id).unwrap().clone();
        assert_eq!((i.name.as_str(), i.conn.home.as_str(), &i.model_dirs), ("moved", to.as_str(), &dirs));
        assert!(conn::ours(&app) && !app.current().unwrap().tabs.is_empty());
        let line = machine::run_script(&i.conn, &format!("{}tr '\\0' ' ' < /proc/$(cat \"$KORAT_HOME/run/{}.pid\")/cmdline", machine::backend_vars(&i.conn), i.conn.name), None, Duration::from_secs(20), false, |_, _| {});
        let line = line.ok().expect("it answers").out;
        assert!(line.contains("--disable-metadata --cache-lru 2"), "{line}");
        app.close_instance(true);
        conn::finish_stops(Duration::from_secs(60));
        assert!(matches!(conn::find(&i.conn), conn::Found::Stopped));
        machine::end_masters();
    }

    /// The connection lost for real: KORAT_LIVE_DIR as above, with a model for pictures on its machine. A run is in the middle of its
    /// steps when every ssh of the app's falls silent, then dies: the window works all the while, says it soon, and the run ends as if
    /// nothing had been.
    #[test]
    #[ignore = "needs a machine with a model"]
    fn a_lost_connection_comes_back() {
        let dir = std::path::PathBuf::from(std::env::var("KORAT_LIVE_DIR").expect("KORAT_LIVE_DIR"));
        let mut hand = Hand::new("lost");
        hand.view.app = App::new(dir, Arc::new(|| {}));
        nodes::start(&mut hand.view.app);
        let id = hand.view.app.saved.instances[0].id;
        instances::open(&mut hand.view.app, id);
        // (the longest a frame took)
        #[track_caller]
        fn until(hand: &mut Hand, what: &str, secs: u64, done: impl Fn(&App) -> bool) -> Duration {
            let (t, mut slowest) = (Instant::now(), Duration::ZERO);
            while !done(&hand.view.app) {
                let f = Instant::now();
                hand.view.pace.hidden();
                hand.view.pace.input();
                hand.view.frame(&mut hand.text, &mut hand.clipboard);
                slowest = slowest.max(f.elapsed());
                let app = &hand.view.app;
                assert!(t.elapsed() < Duration::from_secs(secs), "{what}: {:?}, {:?}", app.conn.link, app.graph.done.first().map(|d| d.words.clone()));
                std::thread::sleep(Duration::from_millis(16));
            }
            eprintln!("{what}: {:.1} s, the slowest frame {} ms", t.elapsed().as_secs_f32(), slowest.as_millis());
            slowest
        }
        let online = |app: &App| app.conn.link == conn::Link::Online && app.conn.models.is_object();
        until(&mut hand, "open", 60, online);
        let app = &mut hand.view.app;
        let family = std::env::var("KORAT_LIVE_FAMILY").unwrap_or_else(|_| "moss".into());
        app.graph.nodes.clear();
        app.graph.wires.clear();
        let c = graph::add_chain(&mut app.graph, 0.0, 0.0, &family);
        let out = app.graph.add(graph::Op::SaveAny, 1440.0, 0.0);
        app.graph.connect(c.dec, 0, out, 0).unwrap();
        if let Some(n) = app.graph.node_mut(c.enc) {
            n.params.insert("prompt".into(), serde_json::json!("a lighthouse on a cliff, stormy sea, photo"));
        }
        if let Some(n) = app.graph.node_mut(c.smp) {
            n.params.insert("steps".into(), serde_json::json!(40.0));
        }
        let base = app.conn.endpoint.clone().unwrap().base;
        graph::enqueue(app, None, None, 1);
        until(&mut hand, "in its steps", 180, |app| app.jobs.values().any(|j| j.step >= 3) || app.graph.run.is_none());
        assert!(hand.view.app.graph.run.is_some(), "{:?}", hand.view.app.graph.done.first().map(|d| d.words.clone()));
        let pids = || String::from_utf8(std::process::Command::new("pgrep").args(["-P", &std::process::id().to_string(), "ssh"]).output().unwrap().stdout).unwrap().split_whitespace().map(str::to_owned).collect::<Vec<_>>();
        let all = pids();
        let signal = |s: &str| std::process::Command::new("kill").arg(s).args(&all).status().unwrap();
        assert!(all.len() >= 2, "a tunnel and a hold: {all:?}");
        signal("-STOP");
        let slow = until(&mut hand, "said to be lost", 25, |app| matches!(app.conn.link, conn::Link::Down(_)));
        assert!(slow < Duration::from_millis(400), "{slow:?}");
        assert!(hand.view.app.graph.run.is_some(), "the run waits");
        signal("-KILL");
        until(&mut hand, "back", 60, online);
        assert_eq!(hand.view.app.conn.endpoint.clone().unwrap().base, base);
        until(&mut hand, "the run over", 240, |app| app.graph.run.is_none());
        let done = hand.view.app.graph.done.first().unwrap();
        assert!(done.ok, "{}", done.words);
        hand.view.app.close_instance(true);
        conn::finish_stops(Duration::from_secs(60));
        machine::end_masters();
    }

    #[test]
    fn saved_workflows_have_a_menu_and_the_last_tab_closed_leads_to_the_instance() {
        let mut hand = Hand::new("side-menu");
        crate::demo::load(&mut hand.view.app, "graph-side-workflows").unwrap();
        hand.frames();
        let row = |name: &str| rect_of(("korat-side-wf", name.to_owned()));
        assert!(row("海报").is_some() && row("人像/半身").is_some() && rect_of(("korat-side-tab", 11u64)).is_none());
        let r = row("局部重绘").unwrap();
        right_click(&mut hand, (r.x + 60.0, r.y + 14.0));
        let menu = rect_of("korat-side-wf-menu").expect("its menu");
        // (打开, a line, 重命名, 创建副本: rows 30 high under 4)
        let line = (menu.h - 8.0 - 5.0 * 30.0) / 2.0;
        hand.click_at((menu.x + 40.0, menu.y + 4.0 + 30.0 + line + 15.0));
        assert_eq!(hand.view.app.dialog, Some(Dialog::WorkflowName));
        crate::library::name_typed().set("重绘".into());
        crate::library::name_done(&mut hand.view.app);
        hand.frames();
        assert!(row("局部重绘").is_none() && row("重绘").is_some());
        crate::library::duplicate(&mut hand.view.app, "重绘");
        hand.frames();
        assert!(row("重绘 2").is_some());
        // every tab closed: the instance's page, the instance still open, none made in its place
        let made = hand.view.app.saved.instances.len();
        while !crate::instances::tabs(&hand.view.app).is_empty() {
            assert!(!hand.view.app.home);
            hand.command('w');
        }
        let app = &hand.view.app;
        assert_eq!((app.home, app.place, app.open, app.saved.instances.len()), (true, Place::Instances, Some(1), made));
        assert!(rect_of(("korat-inst-side", 1u64)).is_some(), "its own page");
        // a new one by the keys
        hand.view.input.keys.push(KeyPress { key: Key::Char('t'), cmd: true, shift: false, alt: false, ctrl: false });
        hand.frames();
        assert!(!hand.view.app.home && crate::instances::tabs(&hand.view.app).len() == 1);
    }

    /// The names typed into a Text are its inputs while the field is typed in: it keeps the keyboard and its caret, and a wire its name.
    #[test]
    fn a_name_typed_into_a_text_is_an_input_at_once() {
        use crate::graph::{Op, def, geom};
        let mut hand = Hand::new("names");
        crate::demo::load(&mut hand.view.app, "graph-shelf-0").unwrap();
        let g = &mut hand.view.app.graph;
        (g.nodes, g.wires, g.pan, g.zoom) = (Vec::new(), Vec::new(), (100.0, 100.0), 1.0);
        let (from, id) = (g.add(Op::Number, 0.0, 300.0), g.add(Op::TextBox, 300.0, 100.0));
        hand.frames();
        hand.click(rect_of(("korat-gw-box", id, "text")));
        for c in "a {cat}, {hat}".chars() {
            hand.type_in(&c.to_string());
        }
        let names = |hand: &Hand| def(hand.view.app.graph.node(id).unwrap().op).inputs.iter().filter(|s| s.widget.is_none()).map(|s| s.name).collect::<Vec<_>>();
        let text = |hand: &Hand| hand.view.app.graph.node(id).unwrap().text("text");
        assert_eq!((text(&hand).as_str(), names(&hand)), ("a {cat}, {hat}", vec!["cat", "hat"]));
        assert_eq!(geom(hand.view.app.graph.node(id).unwrap()).inputs.iter().filter(|p| !p.0.is_nan()).count(), 4, "two names and the options' own");
        hand.view.app.graph.connect(from, 0, id, 1).unwrap();
        hand.frames();
        // back over the last name, letter by letter, and another in its place
        let key = |hand: &mut Hand, k: Key, n: usize| {
            for _ in 0..n {
                hand.view.input.keys.push(KeyPress { key: k, cmd: false, shift: false, alt: false, ctrl: false });
                hand.frames();
            }
        };
        key(&mut hand, Key::Left, 1);
        key(&mut hand, Key::Backspace, 3);
        assert_eq!((text(&hand).as_str(), names(&hand), hand.view.app.graph.wires.len()), ("a {cat}, {}", vec!["cat"], 0));
        for c in "dog".chars() {
            hand.type_in(&c.to_string());
        }
        assert_eq!((text(&hand).as_str(), names(&hand)), ("a {cat}, {dog}", vec!["cat", "dog"]));
        assert_eq!(hand.view.app.graph.input_of(id, 1), Some((from, 0)));
    }

    /// The field of the key being set where its key itself is typed.
    #[test]
    fn a_change_of_theme_goes_over_by_degrees_and_one_on_the_way_starts_from_where_it_was() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let Ok(gpu) = Gpu::new(instance, None) else { return eprintln!("no GPU here") };
        let gpu = Arc::new(gpu);
        let mut renderer = Renderer::new(gpu.clone());
        let mut hand = Hand::new("fade");
        let size = (320, 200);
        hand.view.size_px = size;
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SURFACE_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let target = texture.create_view(&Default::default());
        // The ground's shade after a frame, and whether another was asked for.
        let mut shade = |hand: &mut Hand, since: f32| {
            if let Some(changed) = &mut hand.view.changed {
                *changed = Instant::now() - Duration::from_secs_f32(since);
            }
            hand.view.pace.hidden();
            hand.view.pace.begin(Instant::now());
            if let Some(looks) = hand.view.frame(&mut hand.text, &mut hand.clipboard).new {
                hand.view.draw(&mut hand.text, &mut renderer, &target, looks);
            }
            let rgba = read_back(&gpu, &texture, size).unwrap();
            (f32::from(rgba[(size.0 as usize * (size.1 as usize - 4) + 4) * 4]), hand.view.pace.due(Instant::now()))
        };
        let near = |a: f32, b: f32| (a - b).abs() <= 3.0;
        hand.view.app.saved.theme = "dark".to_owned();
        for _ in 0..3 {
            shade(&mut hand, 0.0);
        }
        let dark = shade(&mut hand, 0.0).0;
        // Less motion asked of the system: at once.
        hand.view.app.saved.theme = "light".to_owned();
        let light = shade(&mut hand, 0.0).0;
        assert!(light > dark + 100.0 && hand.view.changed.is_none(), "{dark} {light}");

        fluent::set_reduced_motion(false);
        hand.view.app.saved.theme = "dark".to_owned();
        let (first, more) = shade(&mut hand, 0.0);
        assert!(near(first, light) && more, "it starts from what was there: {first}");
        let (half, more) = shade(&mut hand, THEME_FADE * 0.5);
        assert!(near(half, (light + dark) / 2.0) && more, "{half}");
        // Back again halfway: from the shade it had got to.
        hand.view.app.saved.theme = "light".to_owned();
        let (turned, _) = shade(&mut hand, THEME_FADE * 0.5);
        assert!(near(turned, half), "{turned} {half}");
        let (half, _) = shade(&mut hand, THEME_FADE * 0.5);
        assert!(near(half, (turned + light) / 2.0), "{half}");
        let (done, _) = shade(&mut hand, THEME_FADE);
        assert!(near(done, light) && hand.view.changed.is_none(), "{done}");
        // A new size has no picture of what was there.
        hand.view.app.saved.theme = "dark".to_owned();
        hand.view.size_px = (300, 200);
        hand.view.frame(&mut hand.text, &mut hand.clipboard);
        assert!(hand.view.changed.is_none());
    }

    #[track_caller]
    fn key_field(app: &App) -> u64 {
        let e = app.media_desk.editing.as_ref().expect("a key is being set");
        hash_key(("field", ("korat-media-secret", e.id.clone(), "key".to_owned(), false)))
    }

    /// The pointer rested on the bar when another app came to the front, and the press that brings the window back is on the canvas:
    /// nothing was drawn in between.
    #[test]
    fn a_press_that_brings_the_window_back_is_heard_where_it_is() {
        use fluent::el::drags_window_at;
        let mut hand = Hand::new("back");
        demo::load(&mut hand.view.app, "graph").unwrap();
        hand.frames();
        let y = ui::BAR_H * 0.5;
        let bare = (0..1440).rev().map(|x| x as f32 + 0.5).find(|x| drags_window_at(*x, y)).expect("the bar has a bare stretch");
        hand.view.input.pointer = Some((bare, y));
        hand.frames();
        assert!(drags_window_at(bare, y), "the pointer on it changes nothing");
        let r = rect_of(ui::GRAPH_CANVAS).unwrap();
        assert!(!drags_window_at(r.x + r.w * 0.5, r.y + r.h * 0.5), "the canvas is not the bar, wherever the pointer was");
        assert!(!drags_window_at(-1.0, -1.0));
        // (under a dialog the bar is not the window's to be dragged by)
        library::ask_name(&mut hand.view.app, None);
        hand.frames();
        assert!(hand.view.app.dialog == Some(Dialog::WorkflowName) && !drags_window_at(bare, y));
    }

    #[test]
    fn the_bar_leads_to_the_settings_where_a_provider_is_added_and_deleted() {
        api::keys::keep_in_memory();
        let mut hand = Hand::new("hand");
        assert!(window_size().0 > 0.0 && hand.view.app.place == Place::Instances);
        for place in [Place::Assets, Place::Instances] {
            hand.click(rect_of(("korat-place", place)));
            assert!(hand.view.app.place == place);
        }
        // (a page of the bar as they are)
        hand.click(rect_of(("korat-place", Place::Settings)));
        assert!(ui::settings::shown(&hand.view.app) && rect_of("korat-settings-rail").is_some() && rect_of("korat-inst-rail").is_none());
        hand.click(rect_of(("korat-place", Place::Settings)));
        assert!(ui::settings::shown(&hand.view.app), "pressed again, it stays");

        // (外观: the whole app's theme, on the page the Agent's host draws, where it opens)
        assert!(hand.view.app.settings == SettingsTab::Look);
        hand.choose("app-theme", 1);
        assert_eq!(hand.view.app.saved.theme, "light");
        assert!(!hand.view.app.theme().dark);
        hand.choose("app-theme", 2);
        assert!(hand.view.app.saved.theme == "dark" && hand.view.app.theme().dark);

        // a leader of language models only: on the page of those, not on the media models'
        hand.click(rect_of(("korat-settings-tab", SettingsTab::Api(Side::Media))));
        assert!(rect_of(("korat-media-row", "openai".to_owned())).is_some() && rect_of(("korat-media-row", "anthropic".to_owned())).is_none());
        hand.click(rect_of(("korat-settings-tab", SettingsTab::Api(Side::Llm))));
        hand.click(rect_of(("korat-media-row", "anthropic".to_owned())));
        assert!(rect_of(("korat-api-plus", "anthropic".to_owned())).is_some() && rect_of("korat-media-pick-open").is_none());
        // (its list is asked for with a key)
        assert!(rect_of(("korat-api-get", "anthropic".to_owned())).is_none());

        // its key, added in a dialog (none is there by itself): kept away from the settings, which only say there is one;
        // the first turns it on
        assert!(hand.view.app.saved.media.keys.is_empty() && hand.view.app.media_desk.editing.is_none() && !Side::Llm.on(&hand.view.app.saved, "anthropic"));
        hand.click(rect_of(("korat-media-key-add", "anthropic".to_owned())));
        assert!(matches!(hand.view.app.dialog, Some(Dialog::MediaKey)));
        hand.click(rect_of(key_field(&hand.view.app)));
        hand.enter("sk-made-up");
        assert!(hand.view.app.dialog.is_none() && Side::Llm.on(&hand.view.app.saved, "anthropic"));
        let k = hand.view.app.saved.media.keys[0].clone();
        for _ in 0..200 {
            hand.frames();
            if api::keys::get(&format!("media/{}", k.id)).is_ok_and(|k| k.is_some()) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(k.provider == "anthropic" && k.has_key);
        assert_eq!(api::keys::get(&format!("media/{}", k.id)), Ok(Some("sk-made-up".into())));
        assert!(!serde_json::to_string(&hand.view.app.saved).unwrap().contains("sk-made-up"));
        assert_eq!(media::llm::at(&hand.view.app.saved, "anthropic").unwrap().key.as_deref(), Some(k.id.as_str()));
        hand.frames();
        assert!(rect_of(("korat-api-get", "anthropic".to_owned())).is_some());
    }

    #[test]
    fn a_provider_is_dragged_to_another_place_of_its_list_and_no_further() {
        let mut hand = Hand::new("provider-order");
        hand.click(rect_of(("korat-place", Place::Settings)));
        hand.click(rect_of(("korat-settings-tab", SettingsTab::Api(Side::Llm))));
        let at = |id: &str| rect_of(("korat-media-row", id.to_owned())).expect("it is listed");
        let middle = |r: Rect| (r.x + r.w * 0.5, r.y + r.h * 0.5);
        let usual = media::order(&hand.view.app.saved);
        let (first, second, third) = (usual[0].clone(), usual[1].clone(), usual[2].clone());
        let picked = hand.view.app.media_desk.picked(Side::Llm).to_owned();

        // past the middle of the one after the next: after it; it is under the pointer on its way, the others make room
        let (from, to) = (middle(at(&first)), middle(at(&third)));
        let tops = (at(&first).y, at(&second).y);
        hand.drag(from, (to.0 + 300.0, to.1 + 4.0), |_| {
            assert!((middle(at(&first)).1 - to.1 - 4.0).abs() < 1.0, "it follows the pointer, up and down only");
            assert_eq!(at(&first).x, at(&third).x);
        });
        assert_eq!(media::order(&hand.view.app.saved)[..3], [second.clone(), third.clone(), first.clone()]);
        assert_eq!(hand.view.app.media_desk.picked(Side::Llm), picked, "it was dragged, not picked");
        let there = || (at(&second).y - tops.0).abs() < 0.5 && (at(&third).y - tops.1).abs() < 0.5;
        for _ in 0..200 {
            hand.frames();
            if there() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(there(), "everything is in its place");

        // far over the top of the list: at its top, and no further
        let from = middle(at(&first));
        hand.drag(from, (from.0, -400.0), |_| assert!((at(&first).y - tops.0).abs() < 0.5));
        assert_eq!(media::order(&hand.view.app.saved), usual);

        // a press that does not move picks it
        hand.click(rect_of(("korat-media-row", second.clone())));
        assert_eq!(hand.view.app.media_desk.picked(Side::Llm), second);
    }

    #[test]
    fn an_api_nodes_keys_are_listed_by_provider_and_one_is_picked() {
        let mut hand = Hand::new("key-menu");
        demo::load(&mut hand.view.app, "graph-api-key").unwrap();
        hand.frames();
        let node = hand.view.app.graph.combo.expect("its keys are open").id;
        let n = hand.view.app.graph.node(node).unwrap();
        // (a group a provider: its name over the names of its keys)
        let groups: Vec<(String, Vec<String>)> = graph::n_api::key_groups(&hand.view.app, n).into_iter().map(|(p, v)| (p, v.into_iter().map(|(_, l)| l).collect())).collect();
        assert_eq!(groups, [("OpenAI".to_owned(), vec!["1".to_owned(), "工作室".to_owned()]), ("ChatGPT".to_owned(), vec!["cat@example.com".to_owned()]), ("中转站".to_owned(), vec!["1".to_owned()])]);
        hand.click(rect_of(("korat-key-choice", "k3".to_owned())));
        let n = hand.view.app.graph.node(node).unwrap();
        assert_eq!(n.text(graph::n_api::KEY), "k3");
        assert!(hand.view.app.graph.combo.is_none());
        assert_eq!(graph::n_api::choice_name(&hand.view.app, n, "k3"), "ChatGPT");
    }

    /// A machine with one diffusion model: the list has it, and it is picked. With none it is said where one goes.
    #[test]
    fn the_only_model_can_be_picked() {
        let mut hand = Hand::new("one-model");
        demo::load(&mut hand.view.app, "graph-bare-0").unwrap();
        let load = hand.view.app.graph.nodes.iter().find(|n| graph::def(n.op).widget("dit").is_some()).expect("diffusion loader").id;
        let open = Some(graph::ComboOpen {id:load, key:"dit", row:None, x:160.0, y:240.0});
        let pick = |hand: &mut Hand| {
            hand.view.app.graph.combo = open;
            hand.frames();
            let list = rect_of("korat-graph-combo").expect("its list is open");
            hand.click_at((list.x + 24.0, list.y + 18.0));
            hand.view.app.graph.node(load).unwrap().text("dit")
        };
        assert_eq!(pick(&mut hand), "");
        hand.view.app.conn.models = serde_json::json!({"diffusion_models": [{"name": "krea2_turbo_bf16.safetensors", "folder": "diffusion_models", "role": "dit", "family": "krea", "family_name": "Krea 2", "blocks": 28, "format": "bf16", "tasks": []}]}).into();
        assert_eq!(pick(&mut hand), "krea2_turbo_bf16.safetensors");
    }

    #[test]
    fn a_media_provider_gets_its_keys_and_one_of_the_users_own_its_models() {
        use crate::media::run::tests::{Server, js};
        use fluent::el::use_state;
        api::keys::keep_in_memory();
        let server = Server::new(|a, _| match a.path.as_str() {
            "/v1/models" if a.headers.get("authorization").is_some_and(|h| h == "Bearer own-made-up") => {
                js(serde_json::json!({"data": [{"id": "black-forest-labs/FLUX.2-pro"}, {"id": "gpt-image-2"}, {"id": "some-chat-model"}, {"id": "kling-v9-relay"}]}))
            }
            "/v1/chat/completions" if a.says("some-chat-model") => js(serde_json::json!({"choices": [{"message": {"content": "OK"}}]})),
            // (a leader's list, at the address its key is given here)
            "/ark/models" if a.headers.get("authorization").is_some_and(|h| h == "Bearer ark-made-up") => js(serde_json::json!({"data": [{"id": "doubao-seedream-5-5-261028"}, {"id": "doubao-seedance-2-6-261215"}, {"id": "doubao-seed-2-0-pro"}]})),
            _ => (401, "application/json", b"{}".to_vec()),
        });
        let mut hand = Hand::new("media-hand");
        // (what it does away from the window is waited for)
        let until = |hand: &mut Hand, what: &str, f: &dyn Fn(&App) -> bool| {
            for _ in 0..400 {
                hand.frames();
                if f(&hand.view.app) {
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            panic!("{what}");
        };
        hand.click(rect_of(("korat-place", Place::Settings)));
        hand.click(rect_of(("korat-settings-tab", SettingsTab::Api(Side::Media))));

        // found by its name; a key added in its dialog is one, and turns it on
        let find = use_state(("korat-media-q", Side::Media), String::new);
        // (the leaders' own services only: a maker that is not one is a format)
        assert!(rect_of(("korat-media-row", "bfl".to_owned())).is_none());
        find.set("volc".into());
        hand.frames();
        hand.click(rect_of(("korat-media-row", "volcengine".to_owned())));
        assert!(hand.view.app.media_desk.editing.is_none(), "a provider with no key has none being set by itself");
        hand.click(rect_of(("korat-media-key-add", "volcengine".to_owned())));
        hand.click(rect_of(key_field(&hand.view.app)));
        hand.enter("ark-made-up");
        let stored = |_: &App, id: &str, is: &str| api::keys::get(&format!("media/{id}")) == Ok(Some(is.into()));
        until(&mut hand, "the key is kept", &|app| matches!(&app.saved.media.keys[..], [k] if k.has_key && k.provider == "volcengine" && stored(app, &k.id, "ark-made-up")));
        let first = hand.view.app.saved.media.keys[0].clone();
        assert!(hand.view.app.media_desk.editing.is_none() && rect_of(("korat-media-key-set", first.id.clone())).is_some(), "set: one line");
        assert!(rect_of(("korat-media-lit", "volcengine".to_owned())).is_some() && Side::Media.on(&hand.view.app.saved, "volcengine"), "on: a green dot");
        assert!(!serde_json::to_string(&hand.view.app.saved).unwrap().contains("made-up"), "the settings only say there is one");

        // another, in its dialog (the caret in its key): cancelled, gone; saved with a key, kept
        hand.click(rect_of(("korat-media-key-add", "volcengine".to_owned())));
        let second = hand.view.app.media_desk.editing.clone().unwrap();
        assert!(second.new && second.name.is_empty() && hand.view.app.saved.media.keys.len() == 1);
        assert_eq!(fluent::el::focused_id(), key_field(&hand.view.app));
        // (a key takes Latin letters only, and the keyboard is switched to them while it is typed in; its name takes any)
        let roman = |hand: &mut Hand| hand.view.frame(&mut hand.text, &mut hand.clipboard).ime_roman;
        assert!(roman(&mut hand));
        hand.click(rect_of(hash_key(("field", ("korat-media-key-name", second.id.clone())))));
        assert!(!roman(&mut hand));
        hand.click(rect_of(key_field(&hand.view.app)));
        assert!(rect_of("korat-media-key-save").is_some());
        hand.click(rect_of("korat-media-key-cancel"));
        assert!(hand.view.app.media_desk.editing.is_none() && hand.view.app.dialog.is_none() && hand.view.app.saved.media.keys.len() == 1);
        hand.click(rect_of(("korat-media-key-add", "volcengine".to_owned())));
        let third = hand.view.app.media_desk.editing.clone().unwrap().id;
        hand.type_in("ark-second");
        hand.click(rect_of("korat-media-key-save"));
        until(&mut hand, "the second key is kept", &|app| app.saved.media.keys.len() == 2 && stored(app, &third, "ark-second"));
        assert_eq!(hand.view.app.saved.media.keys[1].name, "2");
        // (set again in its dialog: its key stays as it was when nothing is typed there)
        hand.click(rect_of(("korat-media-key-set", third.clone())));
        assert!(matches!(hand.view.app.dialog, Some(Dialog::MediaKey)) && !hand.view.app.media_desk.editing.as_ref().unwrap().new);
        hand.click(rect_of(hash_key(("field", ("korat-media-key-name", third.clone())))));
        hand.type_in("x");
        hand.click(rect_of("korat-media-key-save"));
        assert!(hand.view.app.media_desk.editing.is_none() && hand.view.app.saved.media.keys[1].name.ends_with('x'));
        assert!(stored(&hand.view.app, &third, "ark-second"));
        hand.click(rect_of(("korat-media-x", third)));
        assert!(matches!(&hand.view.app.saved.media.keys[..], [k] if k.id == first.id));

        // turned off, it runs nothing; on again, it does
        hand.view.app.saved.media.has.insert("volcengine".into(), vec![media::OwnModel { key: "seedream-5-5".into(), ..Default::default() }]);
        let seedream = media::catalog::model("seedream-5-5").unwrap();
        assert_eq!(media::choices(&hand.view.app.saved, seedream), [first.id.clone()]);
        hand.click(rect_of(("korat-media-on", "volcengine".to_owned())));
        assert!(!Side::Media.on(&hand.view.app.saved, "volcengine") && rect_of(("korat-media-lit", "volcengine".to_owned())).is_none());
        assert!(media::choices(&hand.view.app.saved, seedream).is_empty());
        assert!(media::chosen(&hand.view.app.saved, seedream, &first.id).unwrap_err().contains("没启用"));
        hand.click(rect_of(("korat-media-on", "volcengine".to_owned())));
        assert!(Side::Media.on(&hand.view.app.saved, "volcengine"));
        // (its language models have a switch of their own, on their page)
        hand.click(rect_of(("korat-media-on", "volcengine".to_owned())));
        hand.click(rect_of(("korat-settings-tab", SettingsTab::Api(Side::Llm))));
        hand.click(rect_of(("korat-media-row", "volcengine".to_owned())));
        assert!(rect_of(("korat-media-lit", "volcengine".to_owned())).is_some() && Side::Llm.on(&hand.view.app.saved, "volcengine"));
        hand.click(rect_of(("korat-media-on", "volcengine".to_owned())));
        hand.click(rect_of(("korat-settings-tab", SettingsTab::Api(Side::Media))));
        hand.click(rect_of(("korat-media-on", "volcengine".to_owned())));
        assert_eq!(Side::ALL.map(|side| side.on(&hand.view.app.saved, "volcengine")), [false, true]);
        hand.view.app.saved.media.has.clear();
        hand.frames();

        // a leader has the media models its list has, once it is asked: none by itself
        assert!(hand.view.app.saved.media.has.is_empty() && rect_of(("korat-media-model", ("volcengine".to_owned(), "seedream-5-5".to_owned()))).is_none());
        hand.view.app.change_media_key(&first.id, |k| k.region = format!("{}/ark", server.base));
        hand.view.app.demo = false;
        // (a press opens what it lists, in the dialog its language models are taken from: kept once they are picked there)
        hand.click(rect_of(("korat-media-fetch", "volcengine".to_owned())));
        assert!(matches!(hand.view.app.dialog, Some(Dialog::MediaList)));
        until(&mut hand, "its media models are listed", &|app| app.media_desk.found.get("volcengine").is_some_and(|v| v.len() == 2));
        assert!(hand.view.app.saved.media.has.is_empty(), "nothing is kept by itself");
        hand.click(rect_of(("korat-pull", "seedance-2-6".to_owned())));
        assert_eq!(hand.view.app.saved.media.has["volcengine"].len(), 1);
        hand.click(rect_of(("korat-pull", "seedance-2-6".to_owned())));
        assert!(hand.view.app.saved.media.has.is_empty());
        hand.click(rect_of("korat-pull-all"));
        hand.click(rect_of("korat-pull-x"));
        assert!(hand.view.app.dialog.is_none());
        let got: Vec<(&str, &str)> = hand.view.app.saved.media.has["volcengine"].iter().map(|m| (m.key.as_str(), m.id.as_str())).collect();
        assert_eq!(got, [("seedream-5-5", ""), ("seedance-2-6", "")]);
        assert!(rect_of(("korat-media-model", ("volcengine".to_owned(), "seedream-5-5".to_owned()))).is_some());
        // (what it calls one is set in a dialog)
        let one = ("volcengine".to_owned(), "seedream-5-5".to_owned());
        hand.click(rect_of(("korat-media-model-set", one.clone())));
        hand.type_in("ep-made-up");
        hand.click(rect_of("korat-media-model-save"));
        assert!(hand.view.app.dialog.is_none());
        assert_eq!(hand.view.app.saved.media.has["volcengine"][0].id, "ep-made-up");
        // (picked by hand too, and taken off)
        hand.click(rect_of("korat-media-pick-open"));
        hand.click(rect_of(("korat-media-pick", "seedream-4-0")));
        hand.click(rect_of("korat-media-pick-x"));
        assert!(hand.view.app.saved.media.has["volcengine"].iter().any(|m| m.key == "seedream-4-0"));
        hand.click(rect_of(("korat-media-model-x", ("volcengine".to_owned(), "seedream-4-0".to_owned()))));
        assert_eq!(hand.view.app.saved.media.has["volcengine"].len(), 2);
        hand.view.app.saved.media.has.clear();
        hand.view.app.demo = true;
        server.log.lock().unwrap().clear();

        // what is set once for all of a provider's models
        find.set("byteplus".into());
        hand.frames();
        hand.click(rect_of(("korat-media-row", "byteplus".to_owned())));
        // (a key's region is picked in its dialog)
        hand.click(rect_of(("korat-media-key-add", "byteplus".to_owned())));
        let new = hand.view.app.media_desk.editing.clone().unwrap().id;
        hand.choose(("korat-media-region", new.clone()), 1);
        hand.click(rect_of(key_field(&hand.view.app)));
        hand.enter("bp-made-up");
        let eu = media::catalog::provider("byteplus").unwrap().regions[1].base.clone();
        assert!(hand.view.app.saved.media.keys.iter().any(|k| k.id == new && k.region == eu));
        media::remove_key(&mut hand.view.app, &new);
        hand.frames();
        let mark = ("korat-media-opt", "byteplus".to_owned(), "watermark".to_owned());
        hand.click(rect_of(mark.clone()));
        assert_eq!(hand.view.app.saved.media.options["byteplus"]["watermark"], serde_json::json!(true));
        hand.click(rect_of(mark));
        assert!(hand.view.app.saved.media.options.is_empty());

        // one of the user's own, added in its dialog (its address and format are there, not on its page), turned on; its
        // key; nothing is asked of it until the button beside its format is pressed, which tells the format it answers in and
        // what it has of the models there are, which it has once it is saved
        find.set(String::new());
        hand.frames();
        hand.click(rect_of("korat-media-add"));
        assert!(matches!(hand.view.app.dialog, Some(Dialog::MediaOwn)) && hand.view.app.saved.media.own.is_empty());
        hand.click(rect_of(hash_key(("field", "korat-own-base"))));
        hand.type_in(&format!("{}/v1", server.base));
        hand.click(rect_of("korat-own-save"));
        let own = hand.view.app.saved.media.own[0].id.clone();
        let o = hand.view.app.saved.media.own[0].clone();
        assert_eq!((o.name.as_str(), o.protocol.as_str(), o.base.as_str()), ("API", media::COMMON, format!("{}/v1", server.base).as_str()));
        assert!(Side::ALL.iter().all(|s| hand.view.app.media_desk.picked(*s) == own) && Side::ALL.iter().all(|s| s.on(&hand.view.app.saved, &own)) && hand.view.app.dialog.is_none());
        assert!(rect_of(hash_key(("field", ("korat-media-base", own.clone())))).is_none() && rect_of(("korat-media-format", own.clone())).is_none(), "its address is in its dialog");
        hand.click(rect_of(("korat-media-key-add", own.clone())));
        hand.click(rect_of(key_field(&hand.view.app)));
        hand.view.app.demo = false;
        hand.enter("own-made-up");
        until(&mut hand, "its key is kept", &|app| app.saved.media.keys.iter().any(|k| k.provider == own && k.has_key));
        assert!(server.log.lock().unwrap().is_empty() && hand.view.app.saved.media.own[0].models.is_empty(), "nothing looks at it by itself");
        hand.click(rect_of(("korat-media-set", own.clone())));
        hand.click(rect_of("korat-own-identify"));
        until(&mut hand, "its address is told", &|app| app.media_desk.draft.as_ref().is_some_and(|d| d.found.is_some() && !d.asking));
        assert!(hand.view.app.saved.media.own[0].models.is_empty(), "kept once it is saved");
        hand.click(rect_of("korat-own-save"));
        assert_eq!(hand.view.app.saved.media.own[0].protocol, media::COMMON);
        let mut got: Vec<(String, String)> = hand.view.app.saved.media.own[0].models.iter().map(|m| (m.key.clone(), m.id.clone())).collect();
        got.sort();
        assert_eq!(got, [("flux-2-pro".to_owned(), "black-forest-labs/FLUX.2-pro".to_owned()), ("gpt-image-2".to_owned(), "gpt-image-2".to_owned())]);

        // its language models, on their page, with the same keys: the rest of its list, to keep, and to try
        let to = |hand: &mut Hand, side: Side| hand.click(rect_of(("korat-settings-tab", SettingsTab::Api(side))));
        assert!(rect_of(("korat-api-get", own.clone())).is_none());
        to(&mut hand, Side::Llm);
        let its = hand.view.app.saved.media.keys.iter().find(|k| k.provider == own).unwrap().id.clone();
        assert!(rect_of(("korat-media-key-set", its)).is_some() && rect_of(("korat-media-fetch", own.clone())).is_none());
        hand.click(rect_of(("korat-api-get", own.clone())));
        until(&mut hand, "its language models are listed", &|app| app.api.found.contains_key(&own));
        let listed: Vec<String> = hand.view.app.api.found[&own].iter().map(|m| m.id.clone()).collect();
        assert_eq!(listed, ["some-chat-model"], "the media models are not among them");
        hand.click(rect_of(("korat-pull", "some-chat-model".to_owned())));
        hand.click(rect_of("korat-pull-x"));
        assert_eq!(hand.view.app.saved.media.llm[&own][0].id, "some-chat-model");
        let one = (own.clone(), "some-chat-model".to_owned());
        hand.click(rect_of(("korat-api-try", one.clone())));
        until(&mut hand, "it answers", &|app| matches!(app.api.trials.get(&one), Some(api::Trial::Done(_))));
        // (set in a dialog; one more is added in the same, by its id, which only one can have)
        hand.click(rect_of(("korat-api-model-set", one.clone())));
        hand.type_in("Chat");
        hand.click(rect_of("korat-api-model-save"));
        assert_eq!(hand.view.app.saved.media.llm[&own][0].shown(), "Chat");
        hand.click(rect_of(("korat-api-plus", own.clone())));
        hand.type_in("some-chat-model");
        hand.click(rect_of("korat-api-model-save"));
        assert!(hand.view.app.dialog.is_some() && hand.view.app.saved.media.llm[&own].len() == 1, "there is one of that id");
        hand.click(rect_of(hash_key(("field", ("korat-api-model-field", "id")))));
        hand.type_in("-2");
        hand.click(rect_of("korat-api-model-save"));
        assert!(hand.view.app.dialog.is_none() && hand.view.app.saved.media.llm[&own][1].id == "some-chat-model-2");
        hand.click(rect_of(("korat-api-model-x", (own.clone(), "some-chat-model-2".to_owned()))));

        // one that looks like media and is none of ours: said which it is
        to(&mut hand, Side::Media);
        hand.click(rect_of(("korat-media-fetch", own.clone())));
        until(&mut hand, "its media models are listed", &|app| !app.media_desk.listing.contains(&own) && app.media_desk.found.contains_key(&own));
        hand.click(rect_of(("korat-media-strange-is", own.clone(), "kling-v9-relay".to_owned())));
        assert!(matches!(&hand.view.app.dialog, Some(Dialog::MediaModels)));
        use_state("korat-media-pick-q", String::new).set("kling-3-0".into());
        hand.frames();
        hand.click(rect_of(("korat-media-pick", "kling-3-0")));
        assert!(matches!(&hand.view.app.dialog, Some(Dialog::MediaList)) && hand.view.app.media_desk.unknown[&own].is_empty(), "back to its list");
        hand.click(rect_of("korat-pull-x"));
        assert!(hand.view.app.saved.media.own[0].models.iter().any(|m| m.key == "kling-3-0" && m.id == "kling-v9-relay"));

        // a maker's own address: the button tells its format by its domain, names it after it, and it has every model of the
        // maker's
        hand.click(rect_of("korat-media-add"));
        hand.click(rect_of(hash_key(("field", "korat-own-base"))));
        hand.type_in("api.minimax.io/v1");
        let d = hand.view.app.media_desk.draft.as_ref().unwrap();
        assert!(d.name.is_empty() && d.protocol == media::COMMON, "typing an address tells nothing");
        hand.click(rect_of("korat-own-identify"));
        hand.click(rect_of("korat-own-save"));
        let maker = hand.view.app.saved.media.own[1].id.clone();
        let o = hand.view.app.saved.media.own[1].clone();
        assert_eq!((o.name.as_str(), o.protocol.as_str(), o.base.as_str()), ("MiniMax", "minimax", "https://api.minimax.io"));
        assert_eq!(media::via(&hand.view.app.saved, media::catalog::model("minimax-h3").unwrap(), &maker).unwrap().proto.id, "minimax");
        // (it tells it again, after another address)
        hand.click(rect_of(("korat-media-set", maker.clone())));
        hand.view.app.media_desk.draft.as_mut().unwrap().base = "https://api-beijing.klingai.com".into();
        hand.frames();
        hand.click(rect_of("korat-own-identify"));
        hand.click(rect_of("korat-own-save"));
        assert_eq!(hand.view.app.saved.media.own[1].protocol, "kling");
        // (an address nobody knows that answers nothing: said, and its format stays)
        let nothing = Server::new(|_, _| (404, "text/html", b"<html>".to_vec()));
        hand.click(rect_of(("korat-media-set", maker.clone())));
        hand.view.app.media_desk.draft.as_mut().unwrap().base = nothing.base.clone();
        hand.frames();
        hand.click(rect_of("korat-own-identify"));
        until(&mut hand, "it is not known", &|app| app.media_desk.draft.as_ref().and_then(|d| d.error.as_ref()).is_some_and(|e| e.starts_with("认不出这个地址")));
        assert_eq!(hand.media_draft_protocol(), "kling");
        hand.click(rect_of("korat-own-cancel"));
        assert!(hand.view.app.media_desk.draft.is_none() && hand.view.app.saved.media.own[1].protocol == "kling" && hand.view.app.saved.media.own[1].base == "https://api-beijing.klingai.com");
        media::remove_own(&mut hand.view.app, &maker);

        // an address of a leader's built in: said, with the way to it
        hand.click(rect_of("korat-media-add"));
        hand.click(rect_of(hash_key(("field", "korat-own-base"))));
        hand.type_in("api.openai.com/v1");
        hand.click(rect_of("korat-own-identify"));
        assert!(hand.view.app.media_desk.draft.as_ref().unwrap().builtin.is_some_and(|p| p.id == "openai"));
        hand.click(rect_of("korat-own-builtin"));
        assert!(hand.view.app.dialog.is_none() && hand.view.app.media_desk.picked(Side::Media) == "openai" && hand.view.app.saved.media.own.len() == 1);
        // (one of the other page's: that page is shown)
        hand.click(rect_of("korat-media-add"));
        hand.click(rect_of(hash_key(("field", "korat-own-base"))));
        hand.type_in("api.anthropic.com");
        hand.click(rect_of("korat-own-identify"));
        hand.click(rect_of("korat-own-builtin"));
        assert!(hand.view.app.settings == SettingsTab::Api(Side::Llm) && hand.view.app.media_desk.picked(Side::Llm) == "anthropic" && hand.view.app.media_desk.picked(Side::Media) == "openai");
        to(&mut hand, Side::Media);
        // (one kept there anyway is that one once its list is asked for: that one gets its key, and is shown, turned on)
        hand.click(rect_of("korat-media-add"));
        hand.click(rect_of(hash_key(("field", "korat-own-base"))));
        hand.type_in("api.openai.com/v1");
        hand.click(rect_of("korat-own-save"));
        let known = hand.view.app.saved.media.own[1].id.clone();
        hand.click(rect_of(("korat-media-key-add", known.clone())));
        hand.click(rect_of(key_field(&hand.view.app)));
        hand.enter("made-up-too");
        until(&mut hand, "its key is kept", &|app| app.saved.media.keys.iter().any(|k| k.provider == known && k.has_key));
        hand.click(rect_of(("korat-media-fetch", known.clone())));
        assert!(hand.view.app.dialog.is_none() && hand.view.app.saved.media.own.len() == 1 && hand.view.app.media_desk.picked(Side::Media) == "openai" && Side::Media.on(&hand.view.app.saved, "openai"));
        let k = hand.view.app.saved.media.keys.iter().find(|k| k.provider == "openai").unwrap().clone();
        // (whether it has one is looked up behind the page)
        until(&mut hand, "it has the key", &|app| app.saved.media.keys.iter().any(|x| x.id == k.id && x.has_key) && api::keys::get(&format!("media/{}", k.id)) == Ok(Some("made-up-too".into())));
        media::remove_key(&mut hand.view.app, &k.id);
        hand.view.app.media_desk.pick(Side::Media, &own);
        hand.frames();

        // deleted in its dialog, which asks first, and takes the key along
        let key = hand.view.app.saved.media.keys.iter().find(|k| k.provider == own).unwrap().id.clone();
        hand.click(rect_of(("korat-media-set", own.clone())));
        hand.click(rect_of("korat-own-delete"));
        assert_eq!(hand.view.app.saved.media.own.len(), 1);
        hand.click(rect_of("korat-own-delete-yes"));
        assert!(hand.view.app.saved.media.own.is_empty() && hand.view.app.saved.media.keys.len() == 1 && hand.view.app.dialog.is_none());
        until(&mut hand, "its key is gone", &|_| api::keys::get(&format!("media/{key}")) == Ok(None));
    }

    #[test]
    fn the_agent_is_a_page_of_the_home_screen_whatever_instance_is_open() {
        let mut hand = Hand::new("agent-home");
        let on_agent = |hand: &Hand| ui::on_agent(&hand.view.app);
        let to_agent = |hand: &mut Hand| {
            hand.click(rect_of(("korat-place", Place::Agent)));
            assert!(ui::on_agent(&hand.view.app) && rect_of("new-task").is_some());
        };
        // there with no instance open at all
        assert!(hand.view.app.open.is_none() && !on_agent(&hand) && rect_of("new-task").is_none());
        to_agent(&mut hand);
        assert!(hand.view.app.agent.failed.is_none());

        // its list, from its own head
        let listed = rect_of("sidebar-head").is_some();
        hand.click(rect_of("list-toggle"));
        assert_ne!(rect_of("sidebar-head").is_some(), listed);
        // ⌘N is the Agent's, and stays on its page
        hand.command('n');
        assert!(on_agent(&hand));
        // nothing to talk to yet and no instance to make a service in: to the instances
        hand.click(rect_of("landing-services"));
        assert!(!on_agent(&hand) && hand.view.app.place == Place::Instances);

        // an instance opens on its graph; its bar has no Agent of its own
        let app = &mut hand.view.app;
        let here = instances::add(app, "box".into(), conn::ConnSettings::default());
        instances::add(app, "other".into(), conn::ConnSettings::default());
        app.load_instance(here);
        app.home = false;
        hand.frames();
        assert!(!on_agent(&hand) && rect_of("korat-tab-agent").is_none() && rect_of("korat-undo").is_some());
        // ⌘W there closes a workflow's tab, as ever
        instances::new_tab(&mut hand.view.app);
        hand.command('w');
        assert_eq!(instances::tabs(&hand.view.app).len(), 1);

        // the instances' menu: the open one and the page of all; the same Agent from the bar, the instance open behind it
        hand.click(rect_of(("korat-place", Place::Instances)));
        assert!(rect_of(("korat-inst-menu", here)).is_some() && !hand.view.app.home);
        hand.click(rect_of("korat-inst-menu-all"));
        assert!(hand.view.app.home && hand.view.app.place == Place::Instances && !on_agent(&hand));
        hand.click(rect_of(("korat-place", Place::Instances)));
        hand.click(rect_of(("korat-inst-menu", here)));
        assert!(!hand.view.app.home && rect_of("korat-undo").is_some());
        to_agent(&mut hand);
        assert!(hand.view.app.open == Some(here) && rect_of("korat-undo").is_none(), "what is the graph's is away");
        // on its page ⌘W closes no workflow behind it
        hand.command('w');
        assert!(on_agent(&hand) && instances::tabs(&hand.view.app).len() == 1);
        // to where the services are: into the open instance, and back to the Agent as it was
        hand.click(rect_of("landing-services"));
        assert!(!hand.view.app.home && !on_agent(&hand));
        to_agent(&mut hand);

        // the instance closing or another opening leaves the Agent's host as it is
        let host = hand.view.app.agent.app.as_deref().map(std::ptr::from_ref);
        hand.click(rect_of(("korat-place", Place::Instances)));
        hand.click(rect_of(("korat-inst-menu-close", here)));
        assert!(hand.view.app.open.is_none() && on_agent(&hand) && rect_of("korat-inst-menu").is_none(), "closed from the Agent's page, which stays");
        to_agent(&mut hand);
        assert!(hand.view.app.open.is_none());
        let other = hand.view.app.saved.instances[1].id;
        hand.view.app.load_instance(other);
        hand.frames();
        assert!(on_agent(&hand) && hand.view.app.agent.app.as_deref().map(std::ptr::from_ref) == host);
    }

    /// An instance whose plugin names an address outside Korat's list opens with the question: which address, enabled or not, always or this time.
    #[test]
    fn a_plugin_with_other_addresses_is_asked_about_when_its_instance_opens() {
        let mut hand = Hand::new("asks-of-a-plugin");
        let (l, other) = crate::plugins::tests::with_pictures("asked-in-a-window", &["https://a.example.com/x/"]);
        graph::library::activate(l);
        let app = &mut hand.view.app;
        let id = instances::add(app, "one".into(), conn::ConnSettings::no_engine());
        hand.frames();
        assert!(rect_of("korat-plugin-on").is_none());
        let open = |hand: &mut Hand| {
            hand.view.app.load_instance(id);
            hand.view.app.home = false;
            hand.frames();
            assert!(rect_of("korat-plugin-on").is_some() && hand.view.app.dialog == Some(app::Dialog::Plugin));
        };
        let enabled = |hand: &Hand| hand.view.app.saved.plugins.iter().map(|e| e.opened.is_none()).collect::<Vec<_>>();
        open(&mut hand);
        hand.click(rect_of("korat-plugin-off"));
        assert!(rect_of("korat-plugin-on").is_none() && hand.view.app.dialog.is_none() && enabled(&hand).is_empty());
        open(&mut hand);
        hand.click(rect_of("korat-plugin-on"));
        assert_eq!((rect_of("korat-plugin-on").is_some(), enabled(&hand)), (false, vec![false]));
        open(&mut hand);
        hand.click(rect_of("korat-plugin-always"));
        hand.click(rect_of("korat-plugin-on"));
        assert_eq!(enabled(&hand), [true]);
        hand.view.app.load_instance(id);
        hand.frames();
        assert!(rect_of("korat-plugin-on").is_none(), "asked once more");
        // on the instance's page it can be taken back
        ui::go(&mut hand.view.app, Place::Instances);
        hand.frames();
        assert!(rect_of(("korat-inst-plugins", id)).is_some());
        hand.click(rect_of(("korat-inst-plugin-x", "open-pictures".to_owned())));
        assert!(enabled(&hand).is_empty());
        let _ = std::fs::remove_dir_all(other);
    }

    /// From the page with no instance on it, its button in the middle, to one with no engine: two steps, and it is open.
    #[test]
    fn an_instance_with_no_engine_is_made_in_two_steps() {
        let mut hand = Hand::new("no-engine");
        hand.click(rect_of(("korat-place", Place::Instances)));
        let (page, new) = (rect_of("korat-page-instances").unwrap(), rect_of("korat-inst-first").unwrap());
        assert!((new.x + new.w * 0.5 - 720.0).abs() < 1.0 && (new.y + new.h * 0.5 - (page.y + page.h * 0.5)).abs() < 80.0, "{new:?} in {page:?}");
        hand.click(Some(new));
        // (a machine first: nothing to go on with until one, or none, is picked)
        assert!(rect_of(("korat-step", 2usize)).is_some());
        hand.click(rect_of(("korat-machine", "none")));
        assert!(rect_of(("korat-step", 1usize)).is_some() && rect_of(("korat-step", 2usize)).is_none(), "no backend to choose");
        assert!(!hand.view.app.setup.busy, "no machine is looked at");
        hand.click(rect_of("korat-conn-next"));
        hand.click(rect_of("korat-conn-create"));
        let app = &hand.view.app;
        let made = app.current().expect("open").clone();
        assert!(app.dialog.is_none() && !app.home && !made.conn.engine() && !made.name.is_empty());
        // its canvas has no models' panel; its page nothing of a machine or a backend
        assert!(rect_of(("korat-rail", "nodes")).is_some() && rect_of(("korat-rail", "models")).is_none());
        ui::go(&mut hand.view.app, Place::Instances);
        hand.frames();
        assert!(rect_of(("korat-inst-del", made.id)).is_some() && rect_of(("korat-inst-version", made.id)).is_none());
        hand.click(rect_of(("korat-inst-close", made.id)));
        assert!(hand.view.app.open.is_none() && hand.view.app.saved.instances.len() == 1);
    }

    #[test]
    fn the_agents_settings_are_pages_of_the_apps_settings() {
        use agent_page::page::{self, SettingsView};
        let mut hand = Hand::new("agent-settings");
        let agent_view = |hand: &mut Hand| agent::host(&mut hand.view.app).and_then(page::settings_open);
        let tab = |view| ("korat-settings-tab", SettingsTab::Agent(view));
        let shown = |hand: &Hand| ui::settings::shown(&hand.view.app);
        // from the bar, before the Agent's page was ever shown: it opens at 外观, which its host draws, and it starts
        assert!(hand.view.app.agent.app.is_none());
        hand.click(rect_of(("korat-place", Place::Settings)));
        assert!(shown(&hand) && hand.view.app.settings == SettingsTab::Look);
        assert!(hand.view.app.agent.app.is_some() && hand.view.app.agent.failed.is_none());
        assert_eq!(agent_view(&mut hand), Some(SettingsView::Appearance));
        // (外观 is this app's page, with no 通用 beside it; the local model is among the Agent's)
        assert!(rect_of(tab(SettingsView::Appearance)).is_none() && rect_of(tab(SettingsView::LocalModel)).is_some());
        assert!(rect_of("local-manage").is_none(), "not on 外观");
        hand.click(rect_of(tab(SettingsView::LocalModel)));
        assert_eq!(agent_view(&mut hand), Some(SettingsView::LocalModel));
        assert!(rect_of("local-manage").is_some());
        hand.click(rect_of(tab(SettingsView::Permissions)));
        assert_eq!(agent_view(&mut hand), Some(SettingsView::Permissions));
        // one of this app's pages that the host does not draw leaves it there
        hand.click(rect_of(("korat-settings-tab", SettingsTab::Api(Side::Media))));
        assert!(hand.view.app.settings == SettingsTab::Api(Side::Media) && agent_view(&mut hand).is_none());
        hand.click(rect_of(tab(SettingsView::Usage)));
        assert_eq!(agent_view(&mut hand), Some(SettingsView::Usage));
        // left for another page of the bar, it is left there too; again (⌘,) where it was left, and back from it
        hand.click(rect_of(("korat-place", Place::Assets)));
        assert!(!shown(&hand) && hand.view.app.place == Place::Assets && agent_view(&mut hand).is_none());
        hand.command(',');
        assert!(shown(&hand) && agent_view(&mut hand) == Some(SettingsView::Usage));
        hand.command(',');
        assert!(hand.view.app.place == Place::Assets && agent_view(&mut hand).is_none());

        // the Agent's page has no settings of its own: what asks for them there goes to these
        hand.click(rect_of(("korat-place", Place::Agent)));
        assert!(rect_of("new-task").is_some());
        hand.click(rect_of("landing-providers"));
        // (its providers are those with language models)
        assert!(shown(&hand) && hand.view.app.settings == SettingsTab::Api(Side::Llm) && agent_view(&mut hand).is_none());
        assert!(rect_of(("korat-media-list", Side::Llm)).is_some() && rect_of(tab(SettingsView::Providers)).is_none() && rect_of("settings-close").is_none(), "this app's page, not the Agent's");
        hand.command(',');
        assert!(ui::on_agent(&hand.view.app));
    }

    /// From a workflow's canvas to the settings and back, the instance open all along.
    #[test]
    fn the_settings_lead_back_to_the_canvas() {
        let mut hand = Hand::new("settings-canvas");
        demo::load(&mut hand.view.app, "graph").unwrap();
        hand.frames();
        let tab = hand.view.app.graph.tab;
        hand.command(',');
        assert!(ui::settings::shown(&hand.view.app) && rect_of(ui::GRAPH_CANVAS).is_none() && hand.view.app.open.is_some());
        hand.command(',');
        assert!(!hand.view.app.home && rect_of(ui::GRAPH_CANVAS).is_some() && hand.view.app.graph.tab == tab);
        // (by its tab too; and from a node's list of keys to the media models' providers)
        hand.command(',');
        hand.click(rect_of(("korat-tab", tab)));
        assert!(!hand.view.app.home && rect_of(ui::GRAPH_CANVAS).is_some());
        demo::load(&mut hand.view.app, "graph-api-key").unwrap();
        hand.frames();
        hand.click(rect_of(("korat-key-choice", String::new())));
        assert!(ui::settings::shown(&hand.view.app) && hand.view.app.settings == SettingsTab::Api(Side::Media));
        assert_eq!(hand.view.app.media_desk.picked(Side::Media), "openai");
    }

    /// The painter of a path open, for a node of a library of its own.
    fn a_path(hand: &mut Hand) -> u64 {
        let mut lib = demo::library(true);
        lib["nodes"].as_array_mut().unwrap().push(serde_json::json!({"key": "walk", "title": "walk", "category": "3D", "out": [{"key": "motion", "type": "motion"}], "options": [{"key": "path", "name": "p", "kind": "button", "opens": "path"}], "run": {"backend": "walk"}}));
        graph::library::activate(graph::library::read(&lib).unwrap());
        let app = &mut hand.view.app;
        let walk = app.graph.add(graph::Op::named("walk"), 0.0, 0.0);
        graph::set_path(app, walk, "path", &[[0.0, 2.0], [-1.5, 3.5]]);
        graph::open_editor(app, walk, graph::EditorKind::Path);
        hand.frames();
        walk
    }

    /// Every painter of the editors, and the 3D viewer, worked by a pointer over the window: what is over a picture must
    /// not keep the press from it.
    #[test]
    fn the_painters_and_the_viewer_hear_the_pointer() {
        use crate::app::ViewTarget;
        use crate::form::Page;
        use crate::graph::{EditorKind, Op, Ty};
        let mut hand = Hand::new("painters");
        let node = |hand: &Hand, op: Op| hand.view.app.graph.nodes.iter().find(|n| n.op == op).unwrap().id;
        let inside = |r: Rect, x: f32, y: f32| (r.x + r.w * x, r.y + r.h * y);

        // a stroke on a picture that has no mask yet
        demo::load(&mut hand.view.app, "graph").unwrap();
        let load = node(&hand, Op::LoadImage);
        hand.view.app.graph.node_mut(load).unwrap().images[0].mask = None;
        graph::open_editor(&mut hand.view.app, load, EditorKind::Mask);
        hand.frames();
        let r = ui::painter::shown(&hand.view.app).unwrap();
        let share = |app: &App| {
            let m = app.media[&Page::Inpaint].mask.as_ref().unwrap();
            m.px.iter().filter(|v| **v > 127).count() as f32 / m.px.len() as f32
        };
        assert_eq!(share(&hand.view.app), 0.0);
        let shown = pics::handed();
        hand.drag(inside(r, 0.2, 0.5), inside(r, 0.8, 0.5), |app| assert!(share(app) > 0.02, "it is painted while the button is down: {}", share(app)));
        assert!(pics::handed() > shown, "and shown");
        let painted = share(&hand.view.app);
        hand.click(rect_of("korat-erase"));
        hand.drag(inside(r, 0.2, 0.5), inside(r, 0.5, 0.5), |_| {});
        let left = share(&hand.view.app);
        assert!(left > 0.0 && left < painted, "{left} {painted}");
        hand.click(rect_of("korat-painter-undo"));
        assert_eq!(share(&hand.view.app), painted);
        graph::close_editor(&mut hand.view.app);
        assert!(hand.view.app.graph.node(load).unwrap().images[0].mask.is_some());

        // a layout box
        let enc = node(&hand, Op::Encode);
        let boxes = |app: &App| app.text_of(Page::Layout).layout.len();
        graph::open_editor(&mut hand.view.app, enc, EditorKind::Layout);
        hand.frames();
        let had = boxes(&hand.view.app);
        let r = rect_of(("korat-layout-canvas", Page::Layout.key())).unwrap();
        hand.drag(inside(r, 0.02, 0.02), inside(r, 0.12, 0.12), |_| {});
        assert_eq!(boxes(&hand.view.app), had + 1);
        graph::close_editor(&mut hand.view.app);

        // a box to segment
        demo::load(&mut hand.view.app, "graph-segment-marks").unwrap();
        hand.frames();
        let cut = hand.view.app.graph.editor.as_ref().unwrap().node;
        let marks = |hand: &Hand| graph::marks::marks_of(&hand.view.app.graph.node(cut).unwrap().params, "marks").len();
        let had = marks(&hand);
        let r = ui::painter::shown(&hand.view.app).unwrap();
        hand.drag(inside(r, 0.05, 0.05), inside(r, 0.2, 0.2), |_| {});
        assert_eq!(marks(&hand), had + 1);

        // a path to walk
        let walk = a_path(&mut hand);
        let points = |hand: &Hand| graph::path_of(hand.view.app.graph.node(walk).unwrap(), "path").len();
        let had = points(&hand);
        let r = rect_of("korat-path-plane").unwrap();
        hand.click_at(inside(r, 0.05, 0.9));
        assert_eq!(points(&hand), had + 1);
        graph::close_editor(&mut hand.view.app);

        // a 3D model turned
        demo::load(&mut hand.view.app, "graph-files").unwrap();
        let (ty, path) = {
            let n = hand.view.app.graph.nodes.iter().find(|n| n.op == Op::LoadMesh).unwrap();
            (Ty::Mesh, graph::input_path(&hand.view.app, &n.input_file()))
        };
        hand.view.app.viewer = Some(ViewTarget::File(ty, path));
        hand.frames();
        let r = rect_of("korat-look").unwrap();
        let was = ui::look3d::turned();
        hand.drag(inside(r, 0.3, 0.5), inside(r, 0.6, 0.5), |_| {});
        assert_ne!(ui::look3d::turned(), was);
    }

    /// A panorama of light in the viewer: whole, from within, turned by the pointer, darker by stops; the next picture starts anew.
    #[test]
    fn a_panorama_is_looked_at_from_within() {
        use crate::app::ViewTarget;
        let inside = |r: Rect, x: f32, y: f32| (r.x + r.w * x, r.y + r.h * y);
        let mut hand = Hand::new("panorama");
        demo::load(&mut hand.view.app, "graph-panorama-flat").unwrap();
        let until = |hand: &mut Hand, what: &str, done: &dyn Fn(&Hand) -> bool| {
            for _ in 0..1000 {
                hand.view.app.tick();
                hand.frames();
                if done(hand) {
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            panic!("{what}");
        };
        until(&mut hand, "nothing was shown", &|h| h.view.app.viewer.is_some());
        hand.frames();
        let path = match &hand.view.app.viewer {
            Some(ViewTarget::Job(j)) => hand.view.app.jobs[j].file.clone().unwrap(),
            other => panic!("{other:?}"),
        };
        assert!(path.ends_with("sky.exr") && rect_of("korat-look").is_none() && rect_of("korat-viewer-zoom").is_some());
        // (darker, whole: the picture drawn is another one, once it is made)
        let own = hand.view.app.jobs.values().find_map(|j| j.image.filter(|_| j.file.as_ref() == Some(&path))).unwrap();
        hand.click(rect_of("korat-expose-down"));
        hand.click(rect_of("korat-expose-down"));
        assert_eq!(ui::expose::stops(&path), -1.0);
        until(&mut hand, "it stays as bright", &|h| ui::expose::picture(&h.view.app, &path, own) != own);
        hand.click(rect_of("korat-viewer-around"));
        let r = rect_of("korat-look").expect("from within");
        assert!(rect_of("korat-viewer-zoom").is_none());
        let was = ui::look3d::turned().unwrap();
        assert_eq!((was.yaw, was.pitch, was.ev), (0.0, 0.0, -1.0));
        hand.drag(inside(r, 0.3, 0.5), inside(r, 0.6, 0.5), |_| {});
        assert!(ui::look3d::turned().unwrap().yaw > 180.0, "what was at the left is in the middle");
        hand.click(rect_of("korat-look-reset"));
        assert_eq!(ui::look3d::turned().unwrap().yaw, 0.0);
        hand.key(Key::Escape, false, false);
        assert!(hand.view.app.viewer.is_none() && ui::look3d::turned().is_none() && ui::expose::stops(&path) == 0.0);
        ui::expose::look_within(false);
    }

    /// A node of a kind with a colour among its options, and where that is on screen.
    fn colour_option(hand: &mut Hand) -> (u64, &'static str, Rect) {
        use crate::graph::W;
        let (op, key) = graph::defs().iter().find_map(|d| Some((d.op, d.widgets.iter().find(|w| matches!(w, W::Color { .. }) && d.more.iter().all(|m| m.show.is_none()))?.key()))).unwrap();
        let app = &mut hand.view.app;
        let id = app.graph.add(op, 3000.0, 100.0);
        graph::set_param(app, id, key, serde_json::json!("#336699"));
        (app.graph.zoom, app.graph.pan) = (1.0, (-2900.0, 0.0));
        graph::save(app);
        hand.frames();
        let n = hand.view.app.graph.node(id).unwrap();
        let r = graph::geom(n).widgets.iter().find(|(i, _)| graph::def(op).widgets[*i].key() == key).unwrap().1;
        let view = graph::view_rect().unwrap();
        (id, key, fluent::rect(view.x - 2900.0 + r.x, view.y + r.y, r.w, r.h))
    }

    #[test]
    fn a_colour_is_picked_from_its_option() {
        let mut hand = Hand::new("colour");
        demo::load(&mut hand.view.app, "graph").unwrap();
        hand.frames();
        let (id, key, row) = colour_option(&mut hand);
        let inside = |r: Rect, x: f32, y: f32| (r.x + r.w * x, r.y + r.h * y);
        let value = |hand: &Hand| hand.view.app.graph.node(id).unwrap().text(key);
        let open = |hand: &Hand| hand.view.app.graph.combo.is_some();

        // its swatch opens it; a drag over the square sets it all the while, and is one step
        hand.click_at((row.right() - 14.0, row.y + row.h * 0.5));
        assert!(open(&hand) && rect_of("korat-colour").is_some());
        let square = rect_of("korat-colour-square").unwrap();
        let app_value = |app: &App| app.graph.node(id).unwrap().text(key);
        hand.drag(inside(square, 0.2, 0.2), inside(square, 1.2, -0.2), |app| assert_eq!(app_value(app), "#0080ff", "as much and as bright as it goes"));
        assert_eq!(value(&hand), "#0080ff");
        hand.command('z');
        assert_eq!(value(&hand), "#336699", "back in one step");
        assert!(open(&hand), "and the picker stays");
        hand.key(Key::Char('z'), true, true);
        assert_eq!(value(&hand), "#0080ff");
        // the hue alone: as much of it, as bright; a grey keeps the hue it came from
        let hues = rect_of("korat-colour-hue").unwrap();
        hand.click_at(inside(hues, 0.0, 0.5));
        assert_eq!(value(&hand), "#ff0000");
        hand.click_at(inside(square, 0.0, 0.5));
        let grey = value(&hand);
        assert_eq!((&grey[1..3], &grey[3..5]), (&grey[3..5], &grey[5..7]));
        hand.click_at(inside(square, 0.999, 0.001));
        assert_eq!(value(&hand), "#ff0000");
        // a basic colour
        hand.click(rect_of(("korat-colour-chip", "#00ff00".to_owned())));
        assert!(value(&hand) == "#00ff00" && open(&hand));
        // Escape closes it; a basic colour is not among the last ones
        hand.key(Key::Escape, false, false);
        assert!(!open(&hand) && hand.view.app.saved.colours.is_empty() && value(&hand) == "#00ff00");

        // typed at once: it has the keyboard as it opens, and takes what a colour is written with
        hand.click_at((row.x + row.w * 0.5, row.y + row.h * 0.5));
        hand.enter("1D35zz57");
        assert_eq!((value(&hand).as_str(), open(&hand)), ("#1d3557", false));
        assert_eq!(hand.view.app.saved.colours, ["#1d3557"]);
        hand.command('z');
        assert_eq!(value(&hand), "#00ff00", "the word is one step");
        // half a colour is none
        hand.click_at((row.right() - 14.0, row.y + row.h * 0.5));
        hand.type_in("12");
        assert_eq!(value(&hand), "#00ff00");
        // a press beside it closes it, and is no more than that to the canvas
        hand.click_at((row.x + 700.0, row.y + 500.0));
        assert!(!open(&hand) && value(&hand) == "#00ff00");

        // a wire into it: the option is the wire's, and no picker's
        let app = &mut hand.view.app;
        let port = graph::widget_input(app.graph.node(id).unwrap().op, key).unwrap();
        let from = app.graph.nodes.iter().find(|n| n.op.key() == "text-box").unwrap().id;
        app.graph.connect(from, 0, id, port).unwrap();
        hand.frames();
        hand.click_at((row.right() - 14.0, row.y + row.h * 0.5));
        assert!(!open(&hand));
    }

    /// In a node too narrow for both, an option's name gives way to its value: a number is there whole, and the two never touch.
    #[test]
    fn an_options_name_never_runs_into_its_value() {
        use crate::graph::{MIN_W, Op, W, def};
        let mut hand = Hand::new("narrow");
        demo::load(&mut hand.view.app, "graph").unwrap();
        (hand.view.app.graph.zoom, hand.view.app.graph.pan) = (1.0, (-3000.0, 0.0));
        // (the numbers with the longest names there are, in either language)
        let mut all: Vec<(Op, &'static str, String)> = graph::offered()
            .filter(|d| d.more.iter().all(|m| m.show.is_none()) && !matches!(d.does(), graph::Does::Api(_)))
            .flat_map(|d| d.widgets.iter().filter(|w| matches!(w, W::Int { .. } | W::Float { .. })).map(|w| (d.op, w.key(), i18n::english(w.label()))))
            .collect();
        all.sort_by_key(|(_, _, name)| std::cmp::Reverse(name.chars().count()));
        for (op, key, name) in all.into_iter().take(12) {
            let g = &mut hand.view.app.graph;
            let id = g.add(op, 3100.0, 100.0);
            let n = g.node_mut(id).unwrap();
            n.w = MIN_W;
            n.params.insert(key.into(), serde_json::json!(16384.0));
            hand.frames();
            let n = hand.view.app.graph.node(id).unwrap();
            let Some((_, r)) = graph::geom(n).widgets.iter().find(|(i, _)| def(op).widgets[*i].key() == key).copied() else { continue };
            let view = graph::view_rect().unwrap();
            let left = view.x - 3000.0 + r.x;
            hand.view.input.pointer = Some((left + r.w * 0.5, view.y + r.y + r.h * 0.5));
            hand.frames();
            let (ends, starts) = ui::name_and_value(id, key, left).expect(&name);
            assert!(ends + 4.0 < starts && starts < r.w - 30.0, "{name}: {ends} {starts}");
            hand.view.app.graph.nodes.retain(|n| n.id != id);
        }
    }

    /// The mask painter by hand and keys: how large the brush is and what it does, the way back, and the picture zoomed and moved under it.
    #[test]
    fn the_mask_is_painted_where_the_pointer_is_however_the_picture_is_seen() {
        use crate::graph::{EditorKind, Op};
        use fluent::el::MouseKey;
        let mut hand = Hand::new("mask");
        demo::load(&mut hand.view.app, "graph").unwrap();
        let load = hand.view.app.graph.nodes.iter().find(|n| n.op == Op::LoadImage).unwrap().id;
        // (a picture larger than masks were painted at before)
        let png = Arc::new(demo::synthetic(3000, 2000, 0.4));
        let (pic, natural) = pics::texture(&png, pics::FULL).unwrap();
        {
            let l = &mut hand.view.app.graph.node_mut(load).unwrap().images[0];
            (l.mask, l.input) = (None, app::InImage::new("large.png".into(), png, natural, Some(pic)));
        }
        graph::open_editor(&mut hand.view.app, load, EditorKind::Mask);
        hand.frames();
        let paint = |app: &App| app.media[&crate::form::Page::Inpaint].mask.as_ref().unwrap() as *const paint::Paint;
        // SAFETY: read at once, while the editor is open
        let mask = |hand: &Hand| unsafe { &*paint(&hand.view.app) };
        assert_eq!((mask(&hand).w, mask(&hand).h), (3000, 2000), "a pixel of the mask for each of the picture");
        let at = |hand: &Hand, x: u32, y: u32| mask(hand).px[(y * 3000 + x) as usize];
        // where a pixel of the picture is in the window now
        let shows = |hand: &Hand, x: f32, y: f32| {
            let r = ui::painter::shown(&hand.view.app).unwrap();
            (r.x + r.w * x / 3000.0, r.y + r.h * y / 2000.0)
        };

        // its size is typed in pixels of the picture, and `]` and `[` step it
        hand.click(rect_of(hash_key(("field", "korat-brush-px"))));
        hand.enter("100");
        assert!(!fluent::el::text_input_focused(), "typed, the keyboard is the painter's again");
        assert!(hand.view.frame(&mut hand.text, &mut hand.clipboard).ime_roman, "whose tools have letters no input method is to compose with");
        let (a, b) = (shows(&hand, 500.0, 500.0), shows(&hand, 1500.0, 500.0));
        hand.drag(a, b, |_| {});
        assert_eq!((at(&hand, 1000, 500), at(&hand, 1000, 455), at(&hand, 1000, 440), at(&hand, 1000, 545), at(&hand, 1000, 560)), (255, 255, 0, 255, 0), "100 across");
        let before = mask(&hand).px.clone();
        hand.key(Key::Char(']'), false, false);
        hand.key(Key::Char(']'), false, false);
        hand.key(Key::Char('['), false, false);
        let c = shows(&hand, 500.0, 1500.0);
        hand.click_at(c);
        assert_eq!((at(&hand, 500, 1555), at(&hand, 500, 1570)), (255, 0), "125 across");
        hand.command('z');
        assert!(mask(&hand).px == before && hand.view.app.graph.editor.is_some(), "a stroke back, in the editor");
        hand.key(Key::Char('z'), true, true);
        assert_eq!(at(&hand, 500, 1500), 255);
        hand.command('z');

        // the right button erases, whatever tool is in hand; E is the eraser and B the brush
        let (a, b) = (shows(&hand, 900.0, 300.0), shows(&hand, 900.0, 700.0));
        hand.drag_with(MouseKey::Right, a, b);
        assert_eq!((at(&hand, 900, 500), at(&hand, 1000, 500)), (0, 255));
        hand.key(Key::Char('e'), false, false);
        let d = shows(&hand, 1200.0, 500.0);
        hand.click_at(d);
        assert_eq!(at(&hand, 1200, 500), 0);
        hand.key(Key::Char('b'), false, false);
        hand.click_at(d);
        assert_eq!(at(&hand, 1200, 500), 255);

        // the wheel zooms about the pointer; what is painted lands where the pointer is all the same
        let p = shows(&hand, 2200.0, 1400.0);
        hand.wheel(p, 1.0);
        hand.wheel(p, 3.0);
        hand.wheel(p, 3.0);
        let r = ui::painter::shown(&hand.view.app).unwrap();
        let now = shows(&hand, 2200.0, 1400.0);
        assert!(r.w > 1500.0 && (now.0 - p.0).abs() < 0.5 && (now.1 - p.1).abs() < 0.5, "{now:?} {p:?}");
        hand.click_at(p);
        assert_eq!((at(&hand, 2200, 1400), at(&hand, 2200, 1300)), (255, 0));
        // the middle button moves it, and so does the space bar held: nothing is painted
        let was = mask(&hand).px.clone();
        hand.drag_with(MouseKey::Middle, p, (p.0 - 120.0, p.1 - 60.0));
        let now = shows(&hand, 2200.0, 1400.0);
        assert!((now.0 - p.0 + 120.0).abs() < 0.5 && (now.1 - p.1 + 60.0).abs() < 0.5, "{now:?} {p:?}");
        ui::set_space(true);
        hand.drag(p, (p.0 + 50.0, p.1), |_| {});
        ui::set_space(false);
        assert!((shows(&hand, 2200.0, 1400.0).0 - now.0 - 50.0).abs() < 0.5 && mask(&hand).px == was);
        // and fitted again
        hand.command('0');
        assert!(ui::painter::shown(&hand.view.app).unwrap().w < 1400.0);

        // Shift: a stroke is straight however the hand went, a click goes on from the last end
        hand.click(rect_of("korat-painter-clear"));
        assert!(!mask(&hand).painted() && rect_of("korat-painter-clear").is_none());
        ui::set_mods(ui::MOD_SHIFT);
        let (a, b) = (shows(&hand, 300.0, 300.0), shows(&hand, 300.0, 1700.0));
        hand.drag(a, b, |_| {});
        let c = shows(&hand, 2700.0, 1700.0);
        hand.click_at(c);
        ui::set_mods(0);
        assert_eq!((at(&hand, 300, 1000), at(&hand, 1500, 1700), at(&hand, 1500, 1000)), (255, 255, 0));
        hand.command('z');
        assert_eq!((at(&hand, 300, 1000), at(&hand, 1500, 1700)), (255, 0), "each a step");

        // all of it at once
        hand.click(rect_of("korat-mask-invert"));
        assert_eq!((at(&hand, 300, 1000), at(&hand, 1500, 1700)), (0, 255));
        hand.click(rect_of("korat-mask-all"));
        assert!(mask(&hand).px.iter().all(|v| *v == 255));
        hand.command('z');
        hand.command('z');
        assert_eq!((at(&hand, 300, 1000), at(&hand, 1500, 1700)), (255, 0));

        // ⌘↵ is done, and what was painted is what comes out of the node
        let painted = mask(&hand).px.clone();
        hand.key(Key::Enter, true, false);
        assert!(hand.view.app.graph.editor.is_none());
        let l = &hand.view.app.graph.node(load).unwrap().images[0];
        assert!(l.mask.as_ref().is_some_and(|m| m.px == painted));
        // Escape too
        graph::open_editor(&mut hand.view.app, load, EditorKind::Mask);
        hand.frames();
        hand.key(Key::Escape, false, false);
        assert!(hand.view.app.graph.editor.is_none());
        assert!(hand.view.app.graph.node(load).unwrap().images[0].mask.as_ref().is_some_and(|m| m.px == painted));
    }

    /// The other editors go back a step at a time and stay open, no further back than they were opened.
    #[test]
    fn the_editors_go_back_and_forward_by_themselves() {
        use crate::form::Page;
        use crate::graph::marks::{At, marks_of};
        use crate::graph::EditorKind;
        use fluent::el::MouseKey;
        let mut hand = Hand::new("editors-undo");
        let inside = |r: Rect, x: f32, y: f32| (r.x + r.w * x, r.y + r.h * y);
        demo::load(&mut hand.view.app, "graph-segment-marks").unwrap();
        hand.frames();

        // marks: the right button says what it is not
        let cut = hand.view.app.graph.editor.as_ref().unwrap().node;
        let marks = |hand: &Hand| marks_of(&hand.view.app.graph.node(cut).unwrap().params, "marks");
        let had = marks(&hand).len();
        let r = ui::painter::shown(&hand.view.app).unwrap();
        hand.click_at(inside(r, 0.1, 0.1));
        hand.drag_with(MouseKey::Right, inside(r, 0.9, 0.1), inside(r, 0.9, 0.1));
        let now = marks(&hand);
        assert_eq!((now.len(), now[had].keep, now[had + 1].keep), (had + 2, true, false));
        hand.command('z');
        hand.command('z');
        assert_eq!(marks(&hand).len(), had);
        hand.command('z');
        assert!(marks(&hand).len() == had && hand.view.app.graph.editor.is_some(), "no further than where it was opened");
        hand.key(Key::Char('z'), true, true);
        assert_eq!(marks(&hand).len(), had + 1);
        hand.click(rect_of("korat-painter-clear"));
        assert!(marks(&hand).is_empty());
        hand.click(rect_of("korat-painter-undo"));
        assert_eq!(marks(&hand).len(), had + 1);
        // zoomed in, a mark lands where the pointer is
        hand.wheel(inside(r, 0.5, 0.5), 3.0);
        let r = ui::painter::shown(&hand.view.app).unwrap();
        hand.click_at(inside(r, 0.5, 0.5));
        let At::Point(x, y) = marks(&hand).last().unwrap().at else { panic!("a point") };
        assert!((x - 0.5).abs() < 0.005 && (y - 0.5).abs() < 0.005, "{x} {y}");

        // a path
        let walk = a_path(&mut hand);
        let points = |hand: &Hand| graph::path_of(hand.view.app.graph.node(walk).unwrap(), "path").len();
        let had = points(&hand);
        let r = rect_of("korat-path-plane").unwrap();
        hand.click_at(inside(r, 0.05, 0.9));
        hand.click_at(inside(r, 0.95, 0.9));
        hand.command('z');
        assert_eq!(points(&hand), had + 1);
        hand.command('x');
        assert_eq!(points(&hand), had + 2, "\u{2318}X is forward, as on the canvas");
        hand.click(rect_of("korat-painter-clear"));
        hand.command('z');
        assert_eq!(points(&hand), had + 2);

        // a layout: a box of the kind chosen, moved, renamed, taken away
        demo::load(&mut hand.view.app, "graph-layout").unwrap();
        hand.frames();
        let enc = hand.view.app.graph.editor.as_ref().unwrap().node;
        graph::close_editor(&mut hand.view.app);
        graph::history_start_for_tests(&mut hand.view.app.graph);
        graph::open_editor(&mut hand.view.app, enc, EditorKind::Layout);
        hand.frames();
        let boxes = |hand: &Hand| hand.view.app.text_of(Page::Layout).layout;
        let start = boxes(&hand);
        let r = rect_of(("korat-layout-canvas", Page::Layout.key())).unwrap();
        assert!((r.w / r.h - 1344.0 / 768.0).abs() < 0.02, "of the shape of the latent it is sampled at");
        hand.click_at(inside(r, 0.5, 0.5));
        hand.click(rect_of(("korat-box-label", 1usize)));
        hand.drag(inside(r, 0.95, 0.65), inside(r, 0.7, 0.95), |_| {});
        assert_eq!((boxes(&hand).len(), boxes(&hand)[3].label.as_str()), (4, "character"));
        hand.click(rect_of(hash_key(("field", ("korat-box-caption", 3usize)))));
        hand.type_in("a dog");
        let b = |hand: &Hand, i: usize| rect_of(("korat-layout-box", i)).map(|r| (r, boxes(hand).len())).unwrap().0;
        let first = b(&hand, 0);
        hand.drag(inside(first, 0.5, 0.5), inside(first, 0.7, 0.5), |_| {});
        let moved = boxes(&hand);
        assert!(moved[3].caption == "a dog" && moved[0].x0 > start[0].x0 + 0.02);
        hand.key(Key::Backspace, false, false);
        assert_eq!(boxes(&hand).len(), 3);
        for left in [&moved, &{ let mut m = moved.clone(); m[0] = start[0].clone(); m }] {
            hand.command('z');
            assert_eq!(&boxes(&hand), left);
        }
        hand.command('z');
        assert_eq!((boxes(&hand).len(), boxes(&hand)[3].caption.as_str()), (4, ""), "the word typed was a step");
        hand.command('z');
        hand.command('z');
        assert_eq!(boxes(&hand), start);
        hand.click(rect_of("korat-painter-redo"));
        assert_eq!(boxes(&hand).len(), 4);
        // (the tags of the whole go with the node)
        hand.click(rect_of(hash_key(("field", "korat-layout-meta"))));
        hand.type_in("ink, night");
        hand.click(rect_of("korat-editor-done"));
        let n = hand.view.app.graph.node(enc).unwrap();
        assert_eq!((n.layout.len(), n.text(graph::LAYOUT_META).as_str()), (4, "ink, night"));
        // on the canvas all of it is one step
        hand.command('z');
        let n = hand.view.app.graph.node(enc).expect("it is there still");
        assert_eq!((&n.layout, n.text(graph::LAYOUT_META).as_str()), (&start, ""));
    }

    /// The request of a Custom API node, typed into its panel: the node has its keys, what is wired stays, and a value
    /// pressed in the last answer is an output.
    #[test]
    fn a_request_typed_into_its_panel_makes_the_node() {
        use crate::graph::{def, n_custom};
        let mut hand = Hand::new("request-panel");
        demo::load(&mut hand.view.app, "graph-api-custom").unwrap();
        hand.frames();
        let app = &mut hand.view.app;
        let id = app.graph.nodes.iter().find(|n| n.op.key() == "custom-api").unwrap().id;
        n_custom::write(app, id, "body", String::new());
        n_custom::write(app, id, "outputs", String::new());
        graph::open_editor(app, id, graph::EditorKind::Advanced);
        hand.frames();
        let slots = |hand: &Hand, out: bool| {
            let d = def(hand.view.app.graph.node(id).unwrap().op);
            if out { &d.outputs } else { &d.inputs }.iter().map(|s| s.name).collect::<Vec<_>>()
        };
        hand.click(rect_of(hash_key(("field", ("korat-request", id, "body")))));
        hand.type_in("{\"prompt\": \"a cat\", \"image\": \"{base64}\"");
        assert!(slots(&hand, false).is_empty(), "no JSON yet: {:?}", slots(&hand, false));
        hand.type_in(", \"steps\": 4}");
        assert_eq!(slots(&hand, false), ["prompt", "image", "steps"]);
        assert_eq!(slots(&hand, true).len(), 1);
        hand.view.app.graph.node_mut(id).unwrap().said = Some(Arc::new(serde_json::json!({"data": [{"url": "https://a.example/1.png"}, {"url": "https://a.example/2.png"}], "pose": "x"})));
        hand.frames();
        // (its rows: `{`, `data: [`, `{`, `url`)
        hand.click(rect_of(("korat-answer", 3usize)));
        assert_eq!((hand.view.app.graph.node(id).unwrap().text("outputs").trim(), slots(&hand, true)), ("data.*.url", vec!["url"]));
        hand.click(rect_of(hash_key(("field", ("korat-request", id, "outputs")))));
        hand.enter("");
        hand.type_in("move: pose");
        assert_eq!(slots(&hand, true), ["url", "move"]);
    }

    #[test]
    fn the_agents_providers_are_those_with_language_models() {
        use agent_client::model::ProviderFamily;
        crate::api::keys::keep_in_memory();
        let mut hand = Hand::new("agent-providers");
        let a = &mut hand.view.app;
        a.saved.media.keys.push(media::Key { id: "agent-k1".into(), provider: "openai".into(), name: "1".into(), has_key: true, ..Default::default() });
        crate::api::keys::set(&media::store_id("agent-k1"), "sk-1").unwrap();
        a.saved.media.llm.insert("openai".into(), vec![crate::api::Model { id: "gpt-x".into(), context: 400_000, vision: true, ..Default::default() }]);
        // (one with no key is not one the Agent can ask)
        a.saved.media.llm.insert("anthropic".into(), vec![crate::api::Model { id: "claude-x".into(), ..Default::default() }]);
        a.saved.media.set_on(Side::Llm, "openai", true);
        a.saved.media.set_on(Side::Llm, "anthropic", true);
        hand.click(rect_of(("korat-place", Place::Agent)));
        let doc = |hand: &mut Hand| agent::host(&mut hand.view.app).map(|m| m.doc.clone()).unwrap();
        let d = doc(&mut hand);
        let ids: Vec<&str> = d.assets.api_providers.iter().filter(|p| p.family != ProviderFamily::ClaudeAgent).map(|p| p.id.as_str()).collect();
        assert_eq!(ids, ["korat-api-openai"], "the document's own, with no models, are gone (the Claude Agent but)");
        assert!(agent_page::page::claude_agent(agent::host(&mut hand.view.app).unwrap()).is_some());
        let p = d.assets.api_providers.iter().find(|p| p.id == "korat-api-openai").unwrap();
        assert_eq!((p.family, p.base_url.as_str(), p.models[0].context_window, p.active_model_id.as_deref()), (ProviderFamily::OpenaiResponses, "https://api.openai.com/v1", Some(400_000), Some("gpt-x")));
        assert_eq!(d.global_settings.active_provider_id.as_deref(), Some("korat-api-openai"));
        let key = |hand: &Hand| media::llm::agent_key(&hand.view.app.agent.keys, "korat-api-openai");
        assert_eq!(key(&hand), Some(Ok(Some("sk-1".into()))));
        // let go of in the settings, gone from the Agent's
        hand.view.app.saved.media.llm.remove("openai");
        hand.frames();
        assert!(doc(&mut hand).assets.api_providers.iter().all(|p| p.family == ProviderFamily::ClaudeAgent) && key(&hand) == Some(Ok(None)));

        // the Claude Agent is among the ones with language models, its side the Agent's own
        let claude = agent_page::page::claude_agent(agent::host(&mut hand.view.app).unwrap()).map(|p| p.id.clone()).unwrap();
        hand.click(rect_of(("korat-place", Place::Settings)));
        hand.click(rect_of(("korat-settings-tab", SettingsTab::Api(Side::Media))));
        assert!(rect_of(("korat-media-row", "claude-agent".to_owned())).is_none(), "the nodes cannot ask it");
        hand.click(rect_of(("korat-settings-tab", SettingsTab::Api(Side::Llm))));
        hand.click(rect_of(("korat-media-row", "claude-agent".to_owned())));
        assert!(rect_of(("provider-enabled", claude.as_str())).is_some() && rect_of("provider-add").is_none(), "its side, without the Agent's list");
        assert!(ui::settings::on_agent(&hand.view.app), "drawn in the Agent's theme");
    }
}

#[cfg(test)]
mod first_frame;
