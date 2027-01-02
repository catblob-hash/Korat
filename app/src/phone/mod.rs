//! What the native interface of a phone (`ios/`) stands on. One [`Phone`] on the main thread has the app, and draws the open workflow's canvas
//! into a layer of the interface's; all else on screen is the interface's own.
//!
//! The two speak C: a handful of functions called at every touch or frame, and [`korat_ask`] for all else, JSON in and out. What the app has to say
//! comes from [`korat_tick`]: the pieces of its state (`state`) that are not as they were told last. The interface keeps no state of the app's.
//!
//! A frame is drawn only when one is due ([`crate::pace`]): [`korat_frame`] says when the next is, and work from another thread wakes the
//! interface, which ticks once for all of it.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_void};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use fluent::theme::Color;
use fluent::ui::{Clipboard, Input};
use fluent::{Gpu, Renderer, TextCtx};
use serde_json::{Value, json};

use crate::app::App;
use crate::ui::flow::touch;
use crate::view::View;

mod acts;
mod keys;
mod plugins;
mod seen;
mod state;
mod turn;

pub use seen::{picture, poster};
pub use state::made;

/// The functions the interface gives this side.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Host {
    /// There is something to tick for. From any thread.
    wake: extern "C" fn(),
    /// The first picture of a video, its longer side at most `side`: RGBA in memory from `malloc`, which this side frees. From any thread but the main one.
    poster: extern "C" fn(path: *const c_char, side: u32, w: *mut u32, h: *mut u32) -> *mut u8,
}

static HOST: OnceLock<Host> = OnceLock::new();

/// What is to be done by the interface, once each: a page to open, a text to copy, a notice.
static SAID: Mutex<Vec<Value>> = Mutex::new(Vec::new());

/// Has the interface do something.
pub fn say(what: Value) {
    SAID.lock().unwrap_or_else(|p| p.into_inner()).push(what);
    if let Some(h) = HOST.get() {
        (h.wake)();
    }
}

/// A text of the interface in its language.
pub fn tr(s: &str) -> String {
    crate::i18n::tr(s).to_string()
}

pub fn color(c: Color) -> String {
    format!("#{:02x}{:02x}{:02x}", c.r, c.g, c.b)
}

/// Why a kind of node does nothing on a phone (none: it does). It starts no programs, so what needs ffmpeg for all it does is not there, nor what other
/// programs on the same computer are for. Plugin functions run in the Wasm interpreter.
pub fn cannot(d: &crate::graph::Def) -> Option<&'static str> {
    // (the tests of the nodes themselves, which this core shares with the desktop, have all of them: docs/ios.md)
    #[cfg(test)]
    if std::env::var_os("KORAT_PHONE_CAN_ALL").is_some() {
        return None;
    }
    use crate::graph::{Do, Does};
    const FILM: [&str; 6] = ["video.split", "video.create", "video.trim", "video.concat", "video.burn-subtitles", "mesh.render-video"];
    d.steps.iter().find_map(|s| match s.does {
        Does::App(Do("mesh.to-blender")) => Some("手机上没有这个节点"),
        Does::App(Do(name)) if FILM.contains(&name) => Some("手机上没有 ffmpeg，这个节点用不了"),
        _ => None,
    })
}

struct NoClipboard;

impl Clipboard for NoClipboard {
    fn get(&mut self) -> Option<String> {
        None
    }
    fn set(&mut self, _: &str) {}
}

struct Phone {
    view: View,
    text: TextCtx,
    renderer: Option<Renderer>,
    /// The pixels of the layer there is to draw into.
    screen: Option<(u32, u32)>,
    /// The app is in front: the graphics card is ours to use only then.
    front: bool,
    /// The pieces of the state as they were told last, by a hash of each.
    told: HashMap<String, u64>,
}

thread_local! {
    static PHONE: RefCell<Option<Phone>> = const { RefCell::new(None) };
}

/// Runs `f` on the phone. Nothing before it is started, nor from within itself.
fn with<R>(f: impl FnOnce(&mut Phone) -> R) -> Option<R> {
    PHONE.with(|p| p.try_borrow_mut().ok()?.as_mut().map(f))
}

impl Phone {
    fn new(dir: std::path::PathBuf) -> Phone {
        crate::outputs::clear_temp(&dir);
        crate::far::keep_in(&dir);
        crate::media::start(&dir);
        let mut app = App::new(dir, Arc::new(|| {
            if let Some(h) = HOST.get() {
                (h.wake)();
            }
        }));
        crate::nodes::start(&mut app);
        app.home = true;
        app.queue_open = true;
        let mut view = View::new(app, 3.0, (1, 1));
        view.input = Input::default();
        let mut text = TextCtx::new(3.0);
        // (some 2 ms of a frame's 8)
        text.new_a_frame = 14;
        Phone { view, text, renderer: None, screen: None, front: true, told: HashMap::new() }
    }

    fn size(&self) -> (f32, f32) {
        (self.view.size_px.0 as f32 / self.view.scale, self.view.size_px.1 as f32 / self.view.scale)
    }

    /// A layer to draw into, `CAMetalLayer`.
    fn attach(&mut self, layer: *mut c_void, w: u32, h: u32, scale: f32) -> Result<(), String> {
        let instance = match &self.renderer {
            Some(r) => r.gpu.instance.clone(),
            None => wgpu::Instance::new(wgpu::InstanceDescriptor { backends: wgpu::Backends::METAL, ..wgpu::InstanceDescriptor::new_without_display_handle() }),
        };
        // SAFETY: the interface keeps the layer for as long as it is attached
        let surface = unsafe { instance.create_surface_unsafe(wgpu::SurfaceTargetUnsafe::CoreAnimationLayer(layer)) }.map_err(|e| e.to_string())?;
        if self.renderer.is_none() {
            self.renderer = Some(Renderer::new(Arc::new(Gpu::new(instance, Some(&surface))?)));
        }
        let gpu = self.renderer.as_ref().expect("made above").gpu.clone();
        let mut config = surface.get_default_config(&gpu.adapter, w.max(1), h.max(1)).ok_or("the layer does not go with the graphics card")?;
        config.format = fluent::gpu::SURFACE_FORMAT;
        config.present_mode = wgpu::PresentMode::AutoVsync;
        config.desired_maximum_frame_latency = 2;
        config.view_formats = vec![];
        // (once: the layer throws when it is told how many pictures it has after a `CAMetalDisplayLink` follows it, and this tells it. Its size, which alone changes
        // later, the interface sets; the pictures come from that link and not by way of this surface: turn.rs)
        surface.configure(&gpu.device, &config);
        self.screen = Some((config.width, config.height));
        self.resize(w, h, scale);
        Ok(())
    }

    fn resize(&mut self, w: u32, h: u32, scale: f32) {
        let size = (w.max(1), h.max(1));
        self.screen = self.screen.map(|_| size);
        (self.view.size_px, self.view.scale, self.view.looks) = (size, scale, None);
        self.view.pace.input();
    }

    /// Draws a frame into what the screen gave for this refresh, if one is due. In how many seconds the next is: 0 with the next refresh, below 0 not before
    /// something happens.
    fn frame(&mut self, turn: Option<turn::Turn>) -> f64 {
        let now = Instant::now();
        if self.view.pace.due(now) && self.front && self.view.app.open.is_some() {
            let (Some(screen), Some(renderer)) = (self.screen, &mut self.renderer) else { return -1.0 };
            // (one from before the layer had this size: the next will do)
            let Some(turn) = turn.filter(|t| t.size() == screen) else { return 0.0 };
            self.view.input.pointer = touch::finger(&self.view.app);
            let made = self.view.frame(&mut self.text, &mut NoClipboard);
            if self.text.next_frame() {
                self.view.pace.input();
            }
            if let Some(looks) = made.new.or(self.view.looks.is_none().then(|| self.view.drawn).flatten()) {
                let to = turn.texture(&renderer.gpu);
                self.view.draw(&mut self.text, renderer, &to.create_view(&Default::default()), looks);
                turn.present(&renderer.gpu);
            }
        }
        let now = Instant::now();
        if self.view.pace.due(now) {
            return if self.front && self.screen.is_some() && self.view.app.open.is_some() { 0.0 } else { -1.0 };
        }
        self.view.pace.next().map_or(-1.0, |at| at.saturating_duration_since(now).as_secs_f64())
    }

    /// Takes what other threads left, and answers what of the state changed by it, and by what was asked since.
    fn tick(&mut self) -> Value {
        let app = &mut self.view.app;
        let mut any = app.sync();
        any |= app.tick();
        crate::services::look(app);
        crate::store::each_frame(app);
        if app.open.is_some() {
            if crate::graph::refresh_families(app) {
                crate::graph::save_auto(app);
            }
            crate::graph::settle(&mut app.graph);
        }
        any |= fluent::el::take_repaint_request();
        if any {
            self.view.pace.work(Instant::now());
        }
        let app = &mut self.view.app;
        // (nobody draws them: they are made anew from what is kept once somebody does)
        if self.renderer.is_none() {
            fluent::gpu::forget_queued();
        }
        crate::pics::sweep();
        let mut said = std::mem::take(&mut *SAID.lock().unwrap_or_else(|p| p.into_inner()));
        if let Some(note) = app.graph.note.take() {
            said.push(json!({"notice": tr(&note), "error": true}));
        }
        said.extend(fluent::el::take_toasts().into_iter().map(|(error, words)| json!({"notice": tr(&words), "error": error})));
        let mut out = serde_json::Map::new();
        for (name, piece) in state::pieces(app) {
            let hash = crate::imgops::fnv64(piece.to_string().as_bytes());
            if self.told.insert(name.clone(), hash) != Some(hash) {
                out.insert(name, piece);
            }
        }
        if !said.is_empty() {
            out.insert("said".into(), Value::Array(said));
        }
        Value::Object(out)
    }

    fn ask(&mut self, v: &Value) -> Value {
        let size = self.size();
        let r = acts::act(&mut self.view.app, v, size);
        self.view.pace.input();
        match r {
            Ok(v) => json!({"ok": v}),
            Err(e) => json!({"error": tr(&e)}),
        }
    }
}

// ---------------------------------------------------------------- C

fn give(bytes: Vec<u8>, len: *mut usize) -> *mut u8 {
    let b = bytes.into_boxed_slice();
    // SAFETY: the interface passes the address of a number of its own
    unsafe { *len = b.len() };
    Box::into_raw(b).cast()
}

/// Lets go of what this side gave.
///
/// # Safety
/// `p` and `len` are what a function here gave, once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn korat_free(p: *mut u8, len: usize) {
    if !p.is_null() {
        // SAFETY: as `give` made it
        drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(p, len)) });
    }
}

/// Starts the app on the folder its files are in. On the main thread, once, before anything else.
///
/// # Safety
/// `dir` is a path, ended by a zero.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn korat_start(dir: *const c_char, host: Host) {
    let _ = HOST.set(host);
    // SAFETY: as said above
    let dir = std::path::PathBuf::from(unsafe { CStr::from_ptr(dir) }.to_string_lossy().into_owned());
    let _ = std::fs::create_dir_all(&dir);
    let phone = Phone::new(dir);
    PHONE.with(|p| *p.borrow_mut() = Some(phone));
}

/// The canvas is drawn into this `CAMetalLayer` from now on, `w` by `h` pixels.
#[unsafe(no_mangle)]
pub extern "C" fn korat_attach(layer: *mut c_void, w: u32, h: u32, scale: f32) -> bool {
    let done = with(|p| p.attach(layer, w, h, scale));
    if let Some(Err(e)) = &done {
        eprintln!("the canvas has nothing to be drawn into: {e}");
    }
    matches!(done, Some(Ok(())))
}

/// The layer goes.
#[unsafe(no_mangle)]
pub extern "C" fn korat_detach() {
    with(|p| p.screen = None);
}

#[unsafe(no_mangle)]
pub extern "C" fn korat_resize(w: u32, h: u32, scale: f32) {
    with(|p| p.resize(w, h, scale));
}

/// Whether the app is in front: behind, nothing is drawn.
#[unsafe(no_mangle)]
pub extern "C" fn korat_front(front: bool) {
    with(|p| {
        p.front = front;
        p.view.looks = None;
        p.view.pace.input();
    });
}

/// See [`Phone::frame`].
///
/// # Safety
/// `drawable` is a `CAMetalDrawable`, or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn korat_frame(drawable: *mut c_void) -> f64 {
    // SAFETY: as said above
    let turn = unsafe { turn::Turn::of(drawable) };
    with(|p| p.frame(turn)).unwrap_or(-1.0)
}

#[unsafe(no_mangle)]
pub extern "C" fn korat_tick(len: *mut usize) -> *mut u8 {
    give(with(|p| p.tick().to_string()).unwrap_or_else(|| "{}".into()).into_bytes(), len)
}

/// Does what is asked, `{"do": …}`: `{"ok": …}`, or `{"error": words}`.
///
/// # Safety
/// `p` has `n` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn korat_ask(p: *const u8, n: usize, len: *mut usize) -> *mut u8 {
    // SAFETY: as said above
    let what: Value = serde_json::from_slice(unsafe { std::slice::from_raw_parts(p, n) }).unwrap_or(Value::Null);
    give(with(|p| p.ask(&what).to_string()).unwrap_or_else(|| r#"{"error":"not started"}"#.into()).into_bytes(), len)
}

#[unsafe(no_mangle)]
pub extern "C" fn korat_pan(dx: f32, dy: f32) {
    with(|p| {
        touch::pan(&mut p.view.app, dx, dy);
        p.view.pace.input();
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn korat_zoom(k: f32, x: f32, y: f32) {
    with(|p| {
        touch::zoom(&mut p.view.app, k, x, y);
        p.view.pace.input();
    });
}

/// The view as it is: the pan and the zoom.
#[unsafe(no_mangle)]
pub extern "C" fn korat_view(x: *mut f32, y: *mut f32, zoom: *mut f32) {
    with(|p| {
        let g = &p.view.app.graph;
        // SAFETY: the interface passes the addresses of numbers of its own
        unsafe { (*x, *y, *zoom) = (g.pan.0, g.pan.1, g.zoom) };
    });
}

/// Puts the view somewhere (while the interface moves it there).
#[unsafe(no_mangle)]
pub extern "C" fn korat_look(x: f32, y: f32, zoom: f32) {
    with(|p| {
        let g = &mut p.view.app.graph;
        (g.pan, g.zoom) = ((x, y), zoom);
        touch::pan(&mut p.view.app, 0.0, 0.0);
        p.view.pace.input();
    });
}

/// The finger pulls what it holds to here. Whether a wire would go in where it is.
#[unsafe(no_mangle)]
pub extern "C" fn korat_pull(x: f32, y: f32) -> bool {
    with(|p| {
        p.view.pace.input();
        touch::pull(&mut p.view.app, x, y)
    })
    .unwrap_or(false)
}

/// The picture of a job, its last step's while it runs: RGBA, colours times alpha, its longer side at most `side`.
#[unsafe(no_mangle)]
pub extern "C" fn korat_picture(job: u64, side: u32, w: *mut u32, h: *mut u32, len: *mut usize) -> *mut u8 {
    let pic = with(|p| p.view.app.jobs.get(&job).and_then(|j| j.preview.or(j.image))).flatten();
    let Some((px, pw, ph)) = pic.and_then(|pic| crate::pics::smaller(pic, side)) else { return std::ptr::null_mut() };
    // SAFETY: the interface passes the addresses of numbers of its own
    unsafe { (*w, *h) = (pw, ph) };
    give(px, len)
}

/// A 3D file as it looks turned so far (degrees) and so near: RGBA, at most `side` by `side`. Off the main thread: a large one takes its time. The last one
/// is kept, to be turned further.
///
/// # Safety
/// `path` is ended by a zero.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn korat_turned(path: *const c_char, yaw: f32, pitch: f32, zoom: f32, side: u32, w: *mut u32, h: *mut u32, len: *mut usize) -> *mut u8 {
    // SAFETY: as said above
    let path = std::path::PathBuf::from(unsafe { CStr::from_ptr(path) }.to_string_lossy().into_owned());
    let Some(img) = seen::turned(&path, yaw, pitch, zoom, side) else { return std::ptr::null_mut() };
    // SAFETY: the interface passes the addresses of numbers of its own
    unsafe { (*w, *h) = img.dimensions() };
    give(img.into_raw(), len)
}

/// An icon of the node library as how much of each of its `px` by `px` pixels it covers. Null: there is none of that name.
///
/// # Safety
/// `name` is ended by a zero.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn korat_icon(name: *const c_char, px: u32, len: *mut usize) -> *mut u8 {
    // SAFETY: as said above
    let name = unsafe { CStr::from_ptr(name) }.to_string_lossy();
    match crate::ui::widgets::icon_mask(&name, px) {
        Some(b) => give(b, len),
        None => std::ptr::null_mut(),
    }
}

/// Verified WebP for a visible card. Called off the UI thread.
///
/// # Safety
/// Both strings are NUL terminated and len points to a writable size.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn korat_preview(dir: *const c_char, hash: *const c_char, len: *mut usize) -> *mut u8 {
    // SAFETY: strings live for the duration of the Swift call.
    let (dir, hash) = unsafe { (CStr::from_ptr(dir), CStr::from_ptr(hash)) };
    let cache = std::path::Path::new(dir.to_str().unwrap_or_default()).join("cache/catalog");
    let bytes = crate::store::assets::preview(&cache, hash.to_str().unwrap_or_default());
    give(bytes.unwrap_or_default(), len)
}

/// The logins there were are looked at, and those that do not answer are made anew at once.
fn look_at_links() {
    crate::far::alive(std::time::Duration::from_millis(1500));
    crate::conn::poke();
}

/// Whether the interface's work goes on for a run behind it.
pub static AT_WORK: AtomicBool = AtomicBool::new(false);

/// Kept for the interface: whether a run is under way.
#[unsafe(no_mangle)]
pub extern "C" fn korat_at_work() -> bool {
    AT_WORK.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests;
