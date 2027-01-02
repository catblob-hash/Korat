//! The application: the document, what was loaded on demand, and the mechanics of talking to the host.

use std::any::{Any, TypeId};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::Instant;

use crate::acting::Acting;
use agent_host::model::AppDocument;
use agent_host::native::{ChannelSink, Host, HostConfig, StartError};
use serde::de::DeserializeOwned;
use serde_json::{json, Value};

pub(crate) type Boxed = Box<dyn FnOnce(&mut App) + Send>;
type ChannelFn = Arc<dyn Fn(Value) + Send + Sync>;

/// How other threads reach the UI thread.
struct Mailbox {
    /// Each job with whether it is quiet ([`Task::post_quiet`]).
    queue: Mutex<Vec<(Boxed, bool)>>,
    wake: Arc<dyn Fn() + Send + Sync>,
    /// What a quiet job wakes instead, once the window has said how ([`App::set_quiet_waker`]).
    quiet_wake: std::sync::OnceLock<Arc<dyn Fn() + Send + Sync>>,
    held: Mutex<Held>,
    released: Condvar,
}

/// The answers a frame is held for ([`App::hold_frame`]).
#[derive(Default)]
struct Held {
    waiting: usize,
    /// One came since the queue was last emptied.
    came: bool,
    /// How often those that were waiting were given up on.
    round: u64,
}

/// Holds the next frame while it lives, for a moment at most ([`App::hold_frame`]).
pub struct FrameHold {
    mailbox: Arc<Mailbox>,
    round: u64,
}

impl Drop for FrameHold {
    fn drop(&mut self) {
        let mut held = self.mailbox.held.lock().unwrap_or_else(|p| p.into_inner());
        // (one that was given up on is not counted any more)
        if held.round == self.round {
            held.waiting -= 1;
            held.came = true;
            self.mailbox.released.notify_all();
        }
    }
}

impl Mailbox {
    fn post(&self, f: Boxed) {
        self.push(f, false);
    }

    fn post_quiet(&self, f: Boxed) {
        self.push(f, true);
    }

    fn push(&self, f: Boxed, quiet: bool) {
        self.queue.lock().unwrap_or_else(|p| p.into_inner()).push((f, quiet));
        match self.quiet_wake.get().filter(|_| quiet) {
            Some(wake) => wake(),
            None => (self.wake)(),
        }
    }
}

#[derive(Default)]
struct Channels {
    table: RwLock<HashMap<String, ChannelFn>>,
    next: Mutex<u64>,
}

/// A channel the host can send on. Its argument form goes into a command's JSON arguments.
#[derive(Clone)]
pub struct Channel {
    id: String,
    channels: Arc<Channels>,
}

impl Channel {
    pub fn arg(&self) -> Value {
        json!({ "__koratChannel": self.id })
    }

    pub fn close(&self) {
        self.channels.table.write().unwrap_or_else(|p| p.into_inner()).remove(&self.id);
    }
}

pub struct StartOptions {
    pub identifier: String,
    pub version: String,
    pub data_dir: PathBuf,
    pub resource_dir: Option<PathBuf>,
    /// Wakes the UI thread when something is waiting for it.
    pub wake: Arc<dyn Fn() + Send + Sync>,
    pub exit: Arc<dyn Fn(i32) + Send + Sync>,
    pub show_window: Arc<dyn Fn() + Send + Sync>,
}

/// The data the upstream renderer kept in `App.tsx`'s top-level state, and everything views reach through.
pub struct App {
    pub host: Host,
    /// Every conversation without its contexts until it is opened.
    pub doc: AppDocument,
    /// Conversations whose contexts have not been loaded yet.
    pub unloaded: HashSet<String>,
    /// The app's own zoom, which scales everything drawn. A view that places something native in the window needs it: the window
    /// knows nothing of it.
    pub window_zoom: f32,
    pub system_dark: bool,
    /// The window's content view, for native child views. Null when headless.
    pub native_view: *mut std::ffi::c_void,
    pub frame_no: u64,
    mailbox: Arc<Mailbox>,
    channels: Arc<Channels>,
    locals: fluent::text::FxMap<TypeId, Box<dyn Any>>,
    push_listeners: Vec<Rc<dyn Fn(&mut App, &Value)>>,
    /// The conversation this runs as when it is not the active one (`acting.rs`), and those the scopes of the page are about.
    pub(crate) acting: Option<Acting>,
    pub(crate) scopes: fluent::text::FxMap<u64, Acting>,
}

use std::rc::Rc;

/// A background job written the way upstream's `async` functions are: sequential, blocking on the host, reaching
/// back to the UI thread for state. This is how to port something full of `await`.
#[derive(Clone)]
pub struct Task {
    host: Host,
    mailbox: Arc<Mailbox>,
    channels: Arc<Channels>,
    acting: Option<Acting>,
}

impl Task {
    /// The host itself, for what it answers with an object rather than JSON.
    pub(crate) fn host(&self) -> &Host {
        &self.host
    }

    /// `await invoke(command, args)`.
    pub fn invoke<T: DeserializeOwned>(&self, command: &str, args: Value) -> Result<T, String> {
        let value = self.host.invoke_blocking(command, args)?;
        serde_json::from_value(value).map_err(|e| format!("{command}: {e}"))
    }

    /// Runs on the UI thread and waits for the answer: reading state, or setting it.
    pub fn update<R: Send + 'static>(&self, f: impl FnOnce(&mut App) -> R + Send + 'static) -> R {
        let (tx, rx) = mpsc::sync_channel(1);
        self.mailbox.post(Acting::carry(&self.acting, Box::new(move |app| {
            let _ = tx.send(f(app));
        })));
        rx.recv().expect("the UI thread outlives its tasks")
    }

    /// The same without waiting.
    pub fn post(&self, f: impl FnOnce(&mut App) + Send + 'static) {
        self.mailbox.post(Acting::carry(&self.acting, Box::new(f)));
    }

    /// A job that changes nothing on screen unless it says so with `fluent::el::repaint`: the window runs it as it arrives,
    /// between frames, and draws nothing for it otherwise. What a stream buffers until its next commit is such a job; the
    /// commit is not.
    pub fn post_quiet(&self, f: impl FnOnce(&mut App) + Send + 'static) {
        self.mailbox.post_quiet(Acting::carry(&self.acting, Box::new(f)));
    }

    /// A channel whose messages run on the UI thread.
    pub fn open_channel(&self, on_message: impl Fn(&mut App, Value) + Send + Sync + 'static) -> Channel {
        open_channel(&self.channels, &self.mailbox, &self.acting, false, on_message)
    }

    /// A channel whose messages are quiet jobs ([`Self::post_quiet`]).
    pub fn open_quiet_channel(&self, on_message: impl Fn(&mut App, Value) + Send + Sync + 'static) -> Channel {
        open_channel(&self.channels, &self.mailbox, &self.acting, true, on_message)
    }
}

fn open_channel(channels: &Arc<Channels>, mailbox: &Arc<Mailbox>, acting: &Option<Acting>, quiet: bool, on_message: impl Fn(&mut App, Value) + Send + Sync + 'static) -> Channel {
    let id = {
        let mut next = channels.next.lock().unwrap_or_else(|p| p.into_inner());
        *next += 1;
        format!("c{next}")
    };
    let on_message = Arc::new(on_message);
    let (mailbox, acting) = (mailbox.clone(), acting.clone());
    let f: ChannelFn = Arc::new(move |value| {
        let on_message = on_message.clone();
        mailbox.push(Acting::carry(&acting, Box::new(move |app| on_message(app, value))), quiet);
    });
    channels.table.write().unwrap_or_else(|p| p.into_inner()).insert(id.clone(), f);
    Channel { id, channels: channels.clone() }
}

impl App {
    /// Wakes the UI thread from anywhere, for something that has its own way of handing over what it has.
    pub fn waker(&self) -> Arc<dyn Fn() + Send + Sync> {
        self.mailbox.wake.clone()
    }

    /// How a quiet job ([`Task::post_quiet`]) wakes the UI thread: a window that runs such jobs between frames
    /// ([`Self::run_quiet_jobs`]) tells them apart this way. Without it they wake it as any job does. Set once.
    pub fn set_quiet_waker(&self, wake: Arc<dyn Fn() + Send + Sync>) {
        let _ = self.mailbox.quiet_wake.set(wake);
    }
}

impl App {
    pub fn start(options: StartOptions) -> Result<Self, StartError> {
        let channels: Arc<Channels> = Arc::new(Channels::default());
        let sink: ChannelSink = {
            let channels = channels.clone();
            Arc::new(move |id: &str, value: Value| {
                let f = channels.table.read().unwrap_or_else(|p| p.into_inner()).get(id).cloned();
                if let Some(f) = f {
                    f(value);
                }
            })
        };
        let mailbox = Arc::new(Mailbox { queue: Mutex::new(Vec::new()), wake: options.wake.clone(), quiet_wake: std::sync::OnceLock::new(), held: Mutex::default(), released: Condvar::new() });
        let main_mailbox = mailbox.clone();
        let run_on_main: Arc<dyn Fn(Box<dyn FnOnce() + Send>) + Send + Sync> = Arc::new(move |f| {
            main_mailbox.post(Box::new(move |_| f()));
        });
        let host = Host::start(
            HostConfig {
                identifier: options.identifier,
                version: options.version,
                local_data_dir: options.data_dir.clone(),
                data_dir: options.data_dir,
                resource_dir: options.resource_dir,
                run_on_main: Some(run_on_main),
                exit: Some(options.exit),
                show_window: Some(options.show_window),
            },
            sink,
        )?;
        let loaded = host.invoke_blocking("load_document", json!({})).map_err(StartError::Unavailable)?;
        let unloaded = loaded.get("unloadedConversationIds").and_then(Value::as_array).map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_owned)).collect()).unwrap_or_default();
        let doc: AppDocument = serde_json::from_value(loaded).map_err(|e| StartError::Unavailable(format!("load_document: {e}")))?;
        let mut app = Self {
            host,
            doc,
            unloaded,
            system_dark: true,
            window_zoom: 1.0,
            native_view: std::ptr::null_mut(),
            frame_no: 0,
            mailbox,
            channels,
            locals: Default::default(),
            push_listeners: Vec::new(),
            acting: None,
            scopes: Default::default(),
        };
        app.subscribe_push_events();
        Ok(app)
    }

    /// Handles what other threads left for the UI thread. Returns whether there was anything besides quiet jobs
    /// ([`Task::post_quiet`]), which ask for a frame themselves if they need one.
    pub fn tick(&mut self) -> bool {
        // (before the queue is taken: what came is in it)
        self.mailbox.held.lock().unwrap_or_else(|p| p.into_inner()).came = false;
        let jobs = std::mem::take(&mut *self.mailbox.queue.lock().unwrap_or_else(|p| p.into_inner()));
        let mut loud = false;
        for (job, quiet) in jobs {
            loud |= !quiet;
            job(self);
        }
        self.follow_workflow_tools();
        loud
    }

    /// Runs what other threads left for the UI thread now, between frames, if all of it is quiet ([`Task::post_quiet`]).
    /// `false` leaves the queue as it is, for the next frame's [`Self::tick`]: something in it is not quiet, or it is empty.
    pub fn run_quiet_jobs(&mut self) -> bool {
        let jobs = {
            let mut queue = self.mailbox.queue.lock().unwrap_or_else(|p| p.into_inner());
            if queue.is_empty() || queue.iter().any(|(_, quiet)| !quiet) {
                return false;
            }
            std::mem::take(&mut *queue)
        };
        for (job, _) in jobs {
            job(self);
        }
        true
    }

    /// `invoke(command, args).then(done)`. `done` runs on the UI thread.
    pub fn invoke<T: DeserializeOwned + Send + 'static>(&self, command: &str, args: Value, done: impl FnOnce(&mut App, Result<T, String>) + Send + 'static) {
        self.ask(command, args, None, done);
    }

    /// [`Self::invoke`] for what a page has nothing to show without: the frame it opens in is held for the answer
    /// ([`Self::hold_frame`]). Only for what this computer answers by itself, in a few milliseconds as a rule.
    pub fn invoke_to_show<T: DeserializeOwned + Send + 'static>(&self, command: &str, args: Value, done: impl FnOnce(&mut App, Result<T, String>) + Send + 'static) {
        self.ask(command, args, Some(self.hold_frame()), done);
    }

    fn ask<T: DeserializeOwned + Send + 'static>(&self, command: &str, args: Value, hold: Option<FrameHold>, done: impl FnOnce(&mut App, Result<T, String>) + Send + 'static) {
        let (mailbox, acting) = (self.mailbox.clone(), self.acting.clone());
        let name = command.to_owned();
        self.host.invoke_detached(command.to_owned(), args, move |result| {
            let result = result.and_then(|v| serde_json::from_value::<T>(v).map_err(|e| format!("{name}: {e}")));
            mailbox.post(Acting::carry(&acting, Box::new(move |app| done(app, result))));
            drop(hold);
        });
    }

    /// Holds the frame being made until this is dropped, or for a moment at most ([`Self::await_held`]): what a page just opened asked
    /// for is on its way, and shown without it the page would flash up empty. Drop it once the answer is posted.
    pub fn hold_frame(&self) -> FrameHold {
        let mut held = self.mailbox.held.lock().unwrap_or_else(|p| p.into_inner());
        held.waiting += 1;
        FrameHold { mailbox: self.mailbox.clone(), round: held.round }
    }

    /// Waits for what holds the frame ([`Self::hold_frame`]), until `until` at most, and takes in what came. `false` when nothing held
    /// it. What did not come in time holds no other frame.
    pub fn await_held(&mut self, until: Instant) -> bool {
        {
            let mut held = self.mailbox.held.lock().unwrap_or_else(|p| p.into_inner());
            if held.waiting == 0 && !held.came {
                return false;
            }
            while held.waiting > 0 {
                let left = until.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    (held.waiting, held.round) = (0, held.round + 1);
                    break;
                }
                held = self.mailbox.released.wait_timeout(held, left).unwrap_or_else(|p| p.into_inner()).0;
            }
        }
        self.tick();
        true
    }

    /// A call whose result only matters if it fails.
    pub fn invoke_logged(&self, command: &str, args: Value) {
        let name = command.to_owned();
        self.invoke::<Value>(command, args, move |_, result| {
            if let Err(e) = result {
                eprintln!("{name}: {e}");
            }
        });
    }

    /// Where the app keeps its files.
    pub fn app_data_dir(&self) -> Option<PathBuf> {
        use tauri::Manager;
        self.host.app().path().app_data_dir().ok()
    }

    /// Runs `f` on a background thread; see [`Task`].
    pub fn spawn(&self, f: impl FnOnce(Task) + Send + 'static) {
        let task = self.task();
        std::thread::Builder::new().name("korat-task".to_owned()).spawn(move || f(task)).expect("thread");
    }

    pub fn task(&self) -> Task {
        Task { host: self.host.clone(), mailbox: self.mailbox.clone(), channels: self.channels.clone(), acting: self.acting.clone() }
    }

    /// A channel whose messages run on the UI thread.
    pub fn open_channel(&self, on_message: impl Fn(&mut App, Value) + Send + Sync + 'static) -> Channel {
        open_channel(&self.channels, &self.mailbox, &self.acting, false, on_message)
    }

    /// Runs a closure on the next frame.
    pub fn post(&self, f: impl FnOnce(&mut App) + Send + 'static) {
        self.mailbox.post(Acting::carry(&self.acting, Box::new(f)));
    }

    /// One value of a type per application: how a view module keeps state that lives as long as the app, without
    /// `App` having to know about it.
    pub fn local<T: Default + 'static>(&mut self) -> &mut T {
        self.locals.entry(TypeId::of::<T>()).or_insert_with(|| Box::new(T::default())).downcast_mut::<T>().expect("keyed by type")
    }

    /// Hears every `AppPushEvent` from the host as JSON (see `src/lib/appEvents.ts`). Dispatch on `"type"`.
    pub fn on_push_event(&mut self, f: impl Fn(&mut App, &Value) + 'static) {
        self.push_listeners.push(Rc::new(f));
    }

    fn subscribe_push_events(&mut self) {
        let channel = self.open_channel(|app, event| {
            let listeners = app.push_listeners.clone();
            for l in listeners {
                l(app, &event);
            }
        });
        let args = json!({ "onEvent": channel.arg() });
        self.invoke_logged("subscribe_app_events", args);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn soon() -> Instant {
        Instant::now() + Duration::from_secs(10)
    }

    #[test]
    fn a_frame_is_held_for_what_its_page_asked_for_and_not_for_what_does_not_come() {
        let mut app = crate::doc::test_support::app_with(Arc::new(|_: &str, _: Value| Ok(Value::Null)), "hold");
        while app.tick() {}
        assert!(!app.await_held(soon()), "nothing was asked for");

        // An answer on its way, and one that was there before anyone waited.
        for wait in [Duration::from_millis(30), Duration::ZERO] {
            let hold = app.hold_frame();
            let task = app.task();
            let answer = std::thread::spawn(move || {
                std::thread::sleep(wait);
                task.post(|app| app.window_zoom += 1.0);
                drop(hold);
            });
            if wait.is_zero() {
                answer.join().unwrap();
            }
            let before = app.window_zoom;
            assert!(app.await_held(soon()));
            assert_eq!(app.window_zoom, before + 1.0, "the answer was taken in");
            assert!(!app.await_held(soon()), "and is waited for once");
        }

        // One that is late is given up on: no later frame waits for it, nor for its coming at last.
        let late = app.hold_frame();
        assert!(app.await_held(Instant::now() + Duration::from_millis(5)));
        assert!(!app.await_held(soon()));
        let next = app.hold_frame();
        drop(late);
        let started = Instant::now();
        assert!(app.await_held(started + Duration::from_millis(20)));
        assert!(started.elapsed() >= Duration::from_millis(20), "the late one does not stand in for the next");
        drop(next);
        assert!(!app.await_held(soon()));
    }
}
