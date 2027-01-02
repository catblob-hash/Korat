//! The page's shell: what the window is on the desktop (`main.rs`). It runs in a worker that has the canvas (`app/web/ui.js`), which calls it for
//! each thing that happens and at each refresh a frame is due.

use std::cell::RefCell;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use fluent::gpu::Target;
use fluent::ui::{Clipboard, CursorKind, Key, KeyPress};
use fluent::{Renderer, TextCtx};
use serde_json::{Value, json};

use super::{disk, page, wire};
use crate::app::App;
use crate::conn::{self, Link};
use crate::graph::{self, mirror};
use crate::pick::Clip;
use crate::view::View;
use crate::{i18n, pics, ui};

#[link(wasm_import_module = "page")]
unsafe extern "C" {
    /// Something waits for the shell's thread.
    #[link_name = "wake"]
    fn wake_page();
}

/// It was woken and has not looked yet.
static WOKEN: AtomicBool = AtomicBool::new(false);

pub fn wake() {
    if !WOKEN.swap(true, Ordering::SeqCst) {
        // SAFETY: a plain call
        unsafe { wake_page() };
    }
}

struct PageClipboard;

impl Clipboard for PageClipboard {
    fn get(&mut self) -> Option<String> {
        page::last_clip().text
    }
    fn set(&mut self, text: &str) {
        crate::pick::put_text(text.to_owned());
    }
}

struct Shell {
    view: View,
    text: TextCtx,
    renderer: Renderer,
    /// The tab of the browser is not the one in view.
    hidden: bool,
    /// What the page was told last: the title, the pointer's look, where words are typed.
    title: String,
    cursor: &'static str,
    typing: Option<[i32; 4]>,
    /// The page's modifiers: shift, control, option, command.
    mods: [bool; 4],
    /// A Mac's keyboard: ⌘ is the command key.
    mac: bool,
}

thread_local! {
    static SHELL: RefCell<Option<Shell>> = const { RefCell::new(None) };
}

fn with<R>(f: impl FnOnce(&mut Shell) -> R) -> Option<R> {
    SHELL.with(|s| s.borrow_mut().as_mut().map(f))
}

/// Room for `len` bytes the page is to write, handed back with one of the calls below.
#[unsafe(no_mangle)]
pub extern "C" fn web_room(len: usize) -> *mut u8 {
    let mut v = std::mem::ManuallyDrop::new(vec![0u8; len]);
    v.as_mut_ptr()
}

/// # Safety
/// `ptr` is from [`web_room`] of this `len`, written by the page.
unsafe fn taken(ptr: *mut u8, len: usize) -> Vec<u8> {
    // SAFETY: as said: made as a vector of just this length
    unsafe { Vec::from_raw_parts(ptr, len, len) }
}

/// # Safety
/// The two from [`web_room`]: a path, and what is in the file (a font that came with the page).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn web_hold(path: *mut u8, path_len: usize, data: *mut u8, len: usize) {
    // SAFETY: as said
    let (path, bytes) = unsafe { (taken(path, path_len), taken(data, len)) };
    disk::hold(&String::from_utf8_lossy(&path), bytes);
    // (one that came later than the page: what nothing could draw may be in it)
    with(|s| {
        s.text.fonts_came();
        s.view.looks = None;
        s.heard();
    });
}

/// # Safety
/// From [`web_room`]: how the page starts, as JSON.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn web_start(ptr: *mut u8, len: usize) {
    // SAFETY: as said
    let v: Value = serde_json::from_slice(&unsafe { taken(ptr, len) }).unwrap_or_default();
    std::panic::set_hook(Box::new(|info| {
        eprintln!("{info}");
        wire::say(&json!({"died": info.to_string()}));
    }));
    let f = |k: &str| v[k].as_f64().unwrap_or(1.0) as f32;
    disk::all(v["tree"].as_str().unwrap_or(""));
    let mut app = App::new(crate::app::data_dir(), Arc::new(wake));
    // (the last library in use, kept there; with none the canvas waits for the backend's)
    crate::nodes::start(&mut app);
    app.system_dark = v["dark"] == true;
    fluent::set_reduced_motion(v["still"] == true);
    // (a tab, a window: the browser's own, whatever a page says)
    fluent::keys::set(v["mac"] == true, &["⌘W", "⌘T", "⌘⇧T", "⌘N"]);
    if let Some(id) = v["instance"].as_u64() {
        app.load_instance(id);
    }
    let scale = f("scale");
    let view = View::new(app, scale, (f("w") as u32, f("h") as u32));
    let mut shell = Shell { view, text: TextCtx::new(scale), renderer: Renderer::new(), hidden: false, title: String::new(), cursor: "", typing: None, mods: [false; 4], mac: v["mac"] == true };
    shell.view.pace.input();
    SHELL.with(|s| *s.borrow_mut() = Some(shell));
}

/// A refresh: draws if a frame is due. Answers in how many milliseconds to come again: 0 the next refresh, below 0 not before something
/// happens.
#[unsafe(no_mangle)]
pub extern "C" fn web_frame() -> f64 {
    with(|s| {
        if WOKEN.swap(false, Ordering::SeqCst) {
            if s.hidden {
                // (nothing to draw on: its work runs, and is on screen once there is)
                s.view.app.tick();
            } else {
                s.view.pace.work(Instant::now());
            }
        }
        for words in page::take_wrong() {
            crate::ui::el::toast_error(words);
            s.view.pace.input();
        }
        if !s.hidden && s.view.pace.due(Instant::now()) {
            s.draw();
        }
        s.next()
    })
    .unwrap_or(-1.0)
}

impl Shell {
    fn next(&mut self) -> f64 {
        if self.hidden {
            return -1.0;
        }
        let now = Instant::now();
        if self.view.pace.due(now) {
            return 0.0;
        }
        self.view.pace.next().map_or(-1.0, |at| at.saturating_duration_since(now).as_secs_f64() * 1000.0 + 0.5)
    }

    fn draw(&mut self) {
        let outcome = self.view.frame(&mut self.text, &mut PageClipboard);
        if let Some(looks) = outcome.new {
            self.view.draw(&mut self.text, &mut self.renderer, &Target, looks);
        }
        self.view.input.zoom_modifier = self.mods[1] || self.mods[3];
        let cursor = if outcome.resize != 0 { resize_cursor(outcome.resize) } else { cursor(outcome.cursor) };
        if cursor != self.cursor {
            self.cursor = cursor;
            wire::say(&json!({"cursor": cursor}));
        }
        let typing = outcome.ime_area.map(|r| [r.x, r.y, r.w, r.h].map(|v| v.round() as i32));
        if typing != self.typing {
            self.typing = typing;
            wire::say(&json!({"typing": typing, "roman": outcome.ime_roman}));
        }
        let title = match self.view.app.current().and_then(|i| i.tabs.iter().find(|t| t.id == i.active_tab)).filter(|_| !self.view.app.home) {
            Some(t) => format!("{} · Korat", i18n::tr(&t.title)),
            None => "Korat".to_owned(),
        };
        if title != self.title {
            wire::say(&json!({"title": title}));
            self.title = title;
        }
    }

    /// Something happened that the views hear of.
    fn heard(&mut self) {
        self.view.pace.input();
    }

    fn cmd(&self) -> bool {
        if self.mac { self.mods[3] } else { self.mods[1] }
    }

    fn set_mods(&mut self, mods: u32) {
        self.mods = [1, 2, 4, 8].map(|b| mods & b != 0);
        let [shift, ctrl, alt, meta] = self.mods;
        let held = [(shift, ui::MOD_SHIFT), (ctrl, ui::MOD_CTRL), (meta, ui::MOD_CMD), (alt, ui::MOD_ALT)];
        ui::set_mods(held.iter().filter(|(on, _)| *on).fold(0, |m, (_, b)| m | b));
        let input = &mut self.view.input;
        (input.shift, input.alt, input.zoom_modifier) = (shift, alt, ctrl || meta);
    }

    /// A key down: its name and its place on the keyboard, as the browser calls them.
    fn key(&mut self, key: &str, code: &str) {
        let one = |s: &str| {
            let mut c = s.chars();
            c.next().filter(|_| c.next().is_none())
        };
        let cmd = self.cmd();
        let what = match key {
            "Enter" => Some(Key::Enter),
            "Backspace" => Some(Key::Backspace),
            "Delete" => Some(Key::Delete),
            "ArrowLeft" => Some(Key::Left),
            "ArrowRight" => Some(Key::Right),
            "ArrowUp" => Some(Key::Up),
            "ArrowDown" => Some(Key::Down),
            "Home" => Some(Key::Home),
            "End" => Some(Key::End),
            "Escape" => Some(Key::Escape),
            "Tab" => Some(Key::Tab),
            "PageUp" => Some(Key::PageUp),
            "PageDown" => Some(Key::PageDown),
            k if cmd => one(k).map(|c| Key::Char(c.to_ascii_lowercase())),
            _ if self.mods[2] => code.strip_prefix("Key").and_then(one).map(|c| Key::Char(c.to_ascii_lowercase())),
            // (a painter's tools have letters)
            k if self.view.app.graph.editor.is_some() && !fluent::el::text_input_focused() => one(k).map(|c| Key::Char(c.to_ascii_lowercase())),
            _ => None,
        };
        if let Some(key) = what {
            let [shift, ctrl, alt, _] = self.mods;
            self.view.input.keys.push(KeyPress { key, shift, cmd, alt, ctrl });
        }
    }
}

fn cursor(c: CursorKind) -> &'static str {
    match c {
        CursorKind::Default => "default",
        CursorKind::Hand => "pointer",
        CursorKind::Text => "text",
        CursorKind::ColResize => "col-resize",
        CursorKind::RowResize => "row-resize",
        CursorKind::Grab => "grab",
        CursorKind::Grabbing => "grabbing",
        CursorKind::Crosshair => "crosshair",
    }
}

fn resize_cursor(edges: u8) -> &'static str {
    use graph::{B, L, R, T};
    match edges {
        e if e == L | T || e == R | B => "nwse-resize",
        e if e == R | T || e == L | B => "nesw-resize",
        e if e & (T | B) != 0 && e & (L | R) == 0 => "ns-resize",
        _ => "ew-resize",
    }
}

// ---------------------------------------------------------------- what happens on the page

/// Something with numbers to it (`ui.js` has the same list):
/// 0 the pointer at (a, b); 1 it left; 2 / 3 button `c` down / up at (a, b); 4 the wheel by (a, b), `c` 1: in notches, 2: a pinch;
/// 5 a size (a, b) at scale c; 6 hidden (a); 7 the keyboard is the page's (a); 8 dark (a); 9 less motion (a);
/// 10 files are dragged over (a, b), c 0: no more. `mods`: shift 1, control 2, option 4, command 8.
#[unsafe(no_mangle)]
pub extern "C" fn web_event(kind: u32, a: f64, b: f64, c: f64, mods: u32) {
    with(|s| {
        s.set_mods(mods);
        let at = (a as f32, b as f32);
        match kind {
            0 => {
                if !s.view.pointer_moved(at) {
                    return;
                }
            }
            1 => s.view.input.pointer = None,
            2 | 3 => {
                // (a press and what came before it are heard one after the other, however fast they are)
                if s.view.input.pressed || s.view.input.released {
                    s.draw();
                }
                let input = &mut s.view.input;
                input.pointer = Some(at);
                match (c as u32, kind) {
                    (0, 2) => {
                        input.double_click = input.second_press(Instant::now());
                        (input.down, input.pressed) = (true, true);
                    }
                    (0, _) => (input.down, input.released) = (false, true),
                    (1, 2) => input.middle_pressed = true,
                    (1, _) => input.middle_released = true,
                    (2, 2) => input.right_pressed = true,
                    (2, _) => input.right_released = true,
                    _ => return,
                }
            }
            4 => {
                let input = &mut s.view.input;
                match c as u32 {
                    1 => {
                        input.scroll += at.1 * fluent::ui::WHEEL_LINE;
                        input.scroll_x += at.0 * fluent::ui::WHEEL_LINE;
                        input.scroll_is_pixels = false;
                    }
                    2 => {
                        input.scroll += at.1 / ui::ZOOM_PER_PX;
                        (input.scroll_is_pixels, input.zoom_modifier) = (true, true);
                    }
                    _ => {
                        input.scroll += at.1;
                        input.scroll_x += at.0;
                        input.scroll_is_pixels = true;
                    }
                }
            }
            5 => {
                (s.view.size_px, s.view.scale) = ((a.max(1.0) as u32, b.max(1.0) as u32), c as f32);
                // (the canvas is empty after a change of its size)
                s.view.looks = None;
            }
            6 => {
                s.hidden = a > 0.0;
                if s.hidden {
                    s.view.pace.hidden();
                } else {
                    s.view.looks = None;
                }
            }
            7 => {
                fluent::el::set_window_key(a > 0.0);
                ui::set_space(false);
            }
            8 => s.view.app.system_dark = a > 0.0,
            9 => fluent::set_reduced_motion(a > 0.0),
            10 => {
                let input = &mut s.view.input;
                input.hovered_file = c > 0.0;
                if c > 0.0 {
                    input.pointer = Some(at);
                } else {
                    input.hovered_paths.clear();
                }
            }
            _ => return,
        }
        s.heard();
    });
}

/// Something with words to it, as JSON: `{"key", "code", "mods"}`, `{"space"}`, `{"text"}`, `{"composing"}`, `{"composed"}`, `{"pasted", "shift"}`,
/// `{"dropped", "x", "y"}`, `{"picked", "files"}`, and what the server says (`{"server"}`).
///
/// # Safety
/// From [`web_room`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn web_said(ptr: *mut u8, len: usize) {
    // SAFETY: as said
    let Ok(v) = serde_json::from_slice::<Value>(&unsafe { taken(ptr, len) }) else { return };
    let word = |k: &str| v[k].as_str().unwrap_or("").to_owned();
    // (files that are there by now: the server's word of them may be later)
    if let Some(l) = v["there"].as_str() {
        disk::changed(l);
    }
    let files = |v: &Value| v.as_array().map(|a| a.iter().filter_map(|f| f.as_str().map(PathBuf::from)).collect::<Vec<_>>());
    if let Some(id) = v["kept"].as_u64() {
        return page::was_picked(id, None);
    }
    if let Some(id) = v["looked"].as_u64() {
        page::pasted(Clip { text: v["text"].as_str().map(str::to_owned), png: PASTED.with(RefCell::take) });
        return page::was_picked(id, None);
    }
    if let Some(id) = v["picked"].as_u64() {
        return page::was_picked(id, files(&v["files"]));
    }
    with(|s| {
        if v["server"].is_object() {
            server(&mut s.view.app, &v["server"]);
        } else if v["key"].is_string() {
            s.set_mods(v["mods"].as_u64().unwrap_or(0) as u32);
            s.key(&word("key"), &word("code"));
        } else if let Some(on) = v["space"].as_bool() {
            ui::set_space(on && !fluent::el::text_input_focused());
        } else if v["text"].is_string() {
            s.view.input.text.push_str(&word("text"));
        } else if v["composing"].is_string() {
            s.view.input.ime_preedit = Some(word("composing")).filter(|t| !t.is_empty());
        } else if v["composed"].is_string() {
            let input = &mut s.view.input;
            input.ime_preedit = None;
            match &mut input.ime_commit {
                Some(before) => before.push_str(&word("composed")),
                None => input.ime_commit = Some(word("composed")),
            }
        } else if v["pasted"].is_object() {
            let text = v["pasted"]["text"].as_str().map(str::to_owned);
            page::pasted(Clip { text, png: PASTED.with(RefCell::take) });
            s.view.input.keys.push(KeyPress { key: Key::Char('v'), shift: v["shift"] == true, cmd: true, alt: false, ctrl: !s.mac });
        } else if let Some(paths) = files(&v["dropped"]) {
            let input = &mut s.view.input;
            input.pointer = Some((v["x"].as_f64().unwrap_or(0.0) as f32, v["y"].as_f64().unwrap_or(0.0) as f32));
            input.hovered_file = false;
            input.hovered_paths.clear();
            input.dropped.extend(paths);
        } else if v["wrong"].is_string() {
            crate::ui::el::toast_error(word("wrong"));
        }
        s.heard();
    });
}

thread_local! {
    /// The picture of the paste that is about to be told.
    static PASTED: RefCell<Option<Vec<u8>>> = const { RefCell::new(None) };
}

/// # Safety
/// From [`web_room`]: the picture of a paste, a PNG.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn web_picture(ptr: *mut u8, len: usize) {
    // SAFETY: as said
    let png = unsafe { taken(ptr, len) };
    PASTED.with(|p| *p.borrow_mut() = Some(png));
}

// ---------------------------------------------------------------- what the server says

/// `tree`: all of its files again; `files`: which changed; `conn`: how its backend is; `tabs`: how runs go; `seen`: a step's picture; `note`:
/// something for the user.
fn server(app: &mut App, v: &Value) {
    if let Some(all) = v["tree"].as_str() {
        disk::all(all);
        crate::outputs::touch();
    }
    if let Some(lines) = v["files"].as_str() {
        disk::changed(lines);
        crate::outputs::touch();
    }
    if v["conn"].is_object() {
        connection(app, &v["conn"]);
    }
    for (tab, pieces) in v["tabs"].as_object().into_iter().flatten() {
        if let (Ok(tab), Some(pieces)) = (tab.parse(), pieces.as_object()) {
            app.in_tab(tab, |app| mirror::take(app, pieces));
        }
    }
    if let Some(png) = v["seen"].as_str().and_then(|b| base64_simd::STANDARD.decode_to_vec(b).ok()) {
        let (tab, job) = (v["tab"].as_u64().unwrap_or(0), v["job"].as_u64().unwrap_or(0));
        let size = app.in_tab(tab, |app| mirror::seen_size(app, job)).flatten();
        app.spawn(move |task| {
            if let Ok((pic, _)) = pics::texture_sized(&png, 1024, size) {
                task.post(move |app| {
                    if app.in_tab(tab, |app| mirror::take_seen(app, job, pic)).is_none() {
                        pic.release();
                    }
                });
            }
        });
    }
    if let Some(words) = v["note"].as_str()
        && !(v["failed"] == true && app.queue_open)
    {
        crate::ui::el::toast_error(words.to_owned());
    }
}

/// How the server's connection to its backend is: the page has the same one.
fn connection(app: &mut App, v: &Value) {
    let words = || v["words"].as_str().unwrap_or("").to_owned();
    let link = match v["link"].as_str().unwrap_or("") {
        "online" => Link::Online,
        "connecting" => Link::Connecting,
        "setup" => Link::NeedsSetup(words()),
        "down" => Link::Down(words()),
        _ => Link::Idle,
    };
    app.conn.backend_version = v["version"].as_str().unwrap_or("").to_owned();
    app.conn.log = v["log"].as_str().map(str::to_owned);
    app.opened = v["opened"].as_u64().unwrap_or(0);
    match (link, v["base"].as_str()) {
        (Link::Online, None) if !app.engine() => {
            if app.conn.endpoint.take().is_some() || app.conn.link != Link::Online {
                crate::nodes::here(app);
            }
        }
        (Link::Online, Some(base)) => conn::follow(app, base.to_owned(), v["times"].as_u64().unwrap_or(0)),
        (link, _) => {
            app.conn.link = link;
            app.conn.endpoint = None;
        }
    }
}
