//! The application state of the window: the instance manager, or the open instance (its backend, its workflow tabs);
//! one instance is open at a time. What outlives the app (`settings.json`) is shared by every `App` of a data folder
//! (the window's, and tests' second ones): each works on its own copy and takes the others' changes at the start of
//! its frame ([`App::sync`]).
//!
//! The open instance has its tab in view as `graph`, its other tabs waiting in `parked`. Work started by a tab posts
//! back through [`App::in_tab`], which swaps that tab's graph in for the call when it is not the one in view.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use fluent::ImageId;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::conn::{Conn, ConnSettings};
use crate::form::{Page, PageText};
use crate::graph::Graph;
use crate::pics::Pic;

type Work = Box<dyn FnOnce(&mut App) + Send>;

/// A handle other threads post work back to the UI thread with.
#[derive(Clone)]
pub struct Task {
    inbox: Arc<Mutex<Vec<Work>>>,
    wake: Arc<dyn Fn() + Send + Sync>,
}

impl Task {
    pub fn post(&self, f: impl FnOnce(&mut App) + Send + 'static) {
        self.inbox.lock().unwrap_or_else(|p| p.into_inner()).push(Box::new(f));
        (self.wake)();
    }
}

/// A workflow tab of an instance.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TabMeta {
    pub id: u64,
    pub title: String,
    /// The saved workflow it is (its name in the library, see `library`; "" = none), and the mark of the state it was
    /// saved (or opened) in.
    pub saved: String,
    pub saved_mark: u64,
}

/// A backend to work with: how to reach it, and its workflow tabs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Instance {
    pub id: u64,
    pub name: String,
    pub conn: ConnSettings,
    pub tabs: Vec<TabMeta>,
    pub active_tab: u64,
    /// Tabs closed, newest last (their files wait in `.closed/`).
    pub closed: Vec<TabMeta>,
}

impl Default for Instance {
    fn default() -> Self {
        Instance { id: 0, name: String::new(), conn: ConnSettings::default(), tabs: Vec::new(), active_tab: 0, closed: Vec::new() }
    }
}

/// What outlives the app: `settings.json` in the data folder.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Saved {
    pub instances: Vec<Instance>,
    /// Nodes dragged (or resized) snap their corner (or size) to the grid.
    pub grid_snap: bool,
    pub grid_size: f32,
    /// Two-finger scrolling on a trackpad pans the canvas (a mouse wheel always zooms).
    pub trackpad_pans: bool,
    /// system | light | dark
    pub theme: String,
    /// The interface's language: "" (the system's) | zh | en.
    pub lang: String,
    /// What the editors borrow from the old pages: the layout editor's boxes, the brush size.
    pub pages: BTreeMap<Page, PageText>,
    pub next_id: u64,
    /// The side panel shown: "workflows", "models", "nodes", "media" ("" = none).
    pub side: String,
}

impl Default for Saved {
    fn default() -> Self {
        Self { instances: Vec::new(), grid_snap: true, grid_size: 20.0, trackpad_pans: false, theme: "system".to_owned(), lang: String::new(), pages: BTreeMap::new(), next_id: 0, side: String::new() }
    }
}

/// A picture the user put in: its file's bytes (sent as they are) and a texture to show it.
#[derive(Clone, Debug)]
pub struct InImage {
    pub name: String,
    pub bytes: Arc<Vec<u8>>,
    pub natural: (u32, u32),
    pub pic: Option<Pic>,
}

impl InImage {
    pub fn release(&self) {
        if let Some(p) = self.pic {
            p.release();
        }
    }
}

/// Something painted on: an inpainting mask (one byte a pixel, 255 = regenerate) or a colour map (RGBA).
pub struct Paint {
    pub w: u32,
    pub h: u32,
    pub color: bool,
    pub px: Vec<u8>,
    pub tex: ImageId,
    pub undo: Vec<Vec<u8>>,
    /// Where the stroke under way last stamped, in canvas pixels.
    pub last: Option<(f32, f32)>,
    /// Bumped on every change, so a request snapshot is taken only once per state.
    pub version: u64,
}

impl Paint {
    pub fn release(&self) {
        fluent::release_image(self.tex);
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Tool {
    #[default]
    Brush,
    Erase,
}

/// A layout box being dragged: which, how, and what it was when the press began.
#[derive(Clone, Debug)]
pub struct Drag {
    pub index: usize,
    /// 0 = move, 1..=4 = corner (top-left, top-right, bottom-right, bottom-left), 5 = drawing a new one
    pub handle: u8,
    pub start: crate::form::LayoutBox,
}

/// What a painter edits: a picture and its mask, or layout boxes (the editors swap a node's in and out).
#[derive(Default)]
pub struct Media {
    pub refs: Vec<InImage>,
    pub init: Option<InImage>,
    pub mask: Option<Paint>,
    pub color: Option<Paint>,
    pub color_source: Option<InImage>,
    pub depth: Option<InImage>,
    pub tool: Tool,
    pub selected_box: Option<usize>,
    pub drag: Option<Drag>,
    pub show_mask: bool,
}

impl Media {
    pub fn fresh() -> Self {
        Media { show_mask: true, ..Media::default() }
    }
}

/// A generation (or a picture made here) as its events tell it.
#[derive(Default)]
pub struct Job {
    /// sending | queued | running | done | error | cancelled
    pub state: String,
    pub stage: String,
    pub step: u64,
    pub total: u64,
    pub ms: f64,
    pub preview: Option<Pic>,
    pub cancel: Arc<std::sync::atomic::AtomicBool>,
    pub remote: Option<String>,
    /// Where it was saved.
    pub file: Option<PathBuf>,
    pub video: bool,
    pub image: Option<Pic>,
    pub natural: Option<(u32, u32)>,
    pub bytes: Option<Arc<Vec<u8>>>,
    pub params: Value,
    pub total_ms: Option<u64>,
    pub error: Option<String>,
}

impl Job {
    pub fn finished(&self) -> bool {
        matches!(self.state.as_str(), "done" | "error" | "cancelled")
    }
}

/// What the viewer shows: a job's picture.
#[derive(Clone, Debug, PartialEq)]
pub enum ViewTarget {
    Job(u64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dialog {
    /// A new instance (`App::editing` none), or the backend version of one.
    Instance,
    /// The name to save the tab in view as, or a saved workflow's new name (see `ui::side`).
    WorkflowName,
}

pub struct App {
    inbox: Arc<Mutex<Vec<Work>>>,
    wake: Arc<dyn Fn() + Send + Sync>,
    pub data_dir: PathBuf,
    pub system_dark: bool,
    pub saved: Saved,
    pub conn: Conn,
    pub media: HashMap<Page, Media>,
    pub jobs: HashMap<u64, Job>,
    pub viewer: Option<ViewTarget>,
    pub dialog: Option<Dialog>,
    /// The instance being edited in the dialog (`None`: a new one), its name and settings before they are applied.
    pub editing: Option<u64>,
    pub draft: Option<ConnSettings>,
    pub draft_name: String,
    /// What the dialog found out about the draft's machine and the work it does there.
    pub setup: crate::machine::Setup,
    /// The release index as last read (for "a newer app is out"), and when it was asked for.
    pub releases: Option<Result<crate::releases::Index, String>>,
    releases_asked: Option<std::time::Instant>,
    /// The newer app being downloaded or waiting for a restart.
    pub update: crate::update::Update,
    /// The instance open (its tabs loaded, its backend running and connected); one at a time.
    pub open: Option<u64>,
    /// The instance manager is in view (the open instance, if any, stays open behind it).
    pub home: bool,
    /// The settings' change this window's copy has.
    seen: u64,
    pub drop_hover: bool,
    /// Pictures drawn from data put in by `demo`: nothing is fetched.
    pub demo: bool,
    /// The open tab.
    pub graph: Graph,
    /// The open instance's other tabs.
    pub parked: HashMap<u64, Graph>,
    /// The pointer is over an empty stretch of the title bar: a press there moves the window (the shell's to do).
    pub over_drag: bool,
    next_id: u64,
}

impl App {
    pub fn new(data_dir: PathBuf, wake: Arc<dyn Fn() + Send + Sync>) -> Self {
        let mut app = Self {
            inbox: Arc::new(Mutex::new(Vec::new())),
            wake,
            data_dir,
            system_dark: true,
            saved: Saved::default(),
            conn: Conn::default(),
            media: HashMap::new(),
            jobs: HashMap::new(),
            viewer: None,
            dialog: None,
            editing: None,
            draft: None,
            draft_name: String::new(),
            setup: Default::default(),
            releases: None,
            releases_asked: None,
            update: Default::default(),
            open: None,
            home: false,
            seen: 0,
            drop_hover: false,
            demo: false,
            graph: Graph::default(),
            parked: HashMap::new(),
            over_drag: false,
            next_id: 0,
        };
        let shared = global().lock().unwrap_or_else(|p| p.into_inner()).get(&app.data_dir).cloned();
        match shared {
            Some((seen, saved)) => (app.seen, app.saved) = (seen, saved),
            None => {
                let raw: Option<Value> = std::fs::read(app.data_dir.join("settings.json")).ok().and_then(|b| serde_json::from_slice(&b).ok());
                let mut saved: Saved = raw.clone().and_then(|v| serde_json::from_value(v).ok()).unwrap_or_default();
                // settings of before: one connection, one graph — the first instance, its first tab
                if saved.instances.is_empty()
                    && let Some(conn) = raw.as_ref().and_then(|v| v.get("conn")).and_then(|c| serde_json::from_value::<ConnSettings>(c.clone()).ok())
                {
                    saved.next_id += 1;
                    let id = saved.next_id;
                    saved.next_id += 1;
                    let tab = saved.next_id;
                    let name = if conn.name.is_empty() { "默认".to_owned() } else { conn.name.clone() };
                    saved.instances.push(Instance { id, name, conn, tabs: vec![TabMeta { id: tab, title: "工作流".into(), saved: String::new(), saved_mark: 0 }], active_tab: tab, closed: Vec::new() });
                    legacy().lock().unwrap_or_else(|p| p.into_inner()).insert(app.data_dir.clone(), (id, app.data_dir.join("graph.json")));
                }
                if saved.grid_size < 2.0 {
                    saved.grid_size = 20.0;
                }
                app.saved = saved;
                crate::i18n::set(crate::i18n::of_setting(&app.saved.lang));
                global().lock().unwrap_or_else(|p| p.into_inner()).insert(app.data_dir.clone(), (0, app.saved.clone()));
            }
        }
        app.next_id = app.saved.next_id.max(1 << 40);
        app
    }

    /// Takes what other `App`s of the data folder changed in the settings since this one last looked.
    pub fn sync(&mut self) {
        let g = global().lock().unwrap_or_else(|p| p.into_inner());
        if let Some((seen, saved)) = g.get(&self.data_dir)
            && *seen != self.seen
        {
            self.seen = *seen;
            self.saved = saved.clone();
            crate::i18n::set(crate::i18n::of_setting(&self.saved.lang));
        }
    }

    /// The machine and name of the open instance.
    pub fn conn_settings(&self) -> Option<ConnSettings> {
        self.current().map(|i| i.conn.clone())
    }

    /// What `/studio/info` says about a model family ({} while it is not known).
    pub fn family_desc(&self, family: &str) -> &Value {
        &self.conn.info["families"][family]
    }

    pub fn next_key(&mut self) -> u64 {
        self.next_id += 1;
        self.next_id
    }

    /// A new id for an instance or a tab (kept in the settings).
    pub fn new_id(&mut self) -> u64 {
        self.saved.next_id += 1;
        self.saved.next_id
    }

    pub fn task(&self) -> Task {
        Task { inbox: self.inbox.clone(), wake: self.wake.clone() }
    }

    /// Reads the release index in the background (for "a newer app is out").
    pub fn check_releases(&mut self) {
        self.releases_asked = Some(std::time::Instant::now());
        self.spawn(|task| {
            let r = crate::releases::fetch();
            task.post(move |app| {
                // (an index that could not be read does not take the place of one that was)
                if r.is_ok() || !matches!(app.releases, Some(Ok(_))) {
                    app.releases = Some(r);
                }
                crate::update::index_read(app);
                fluent::el::repaint();
            });
        });
    }

    /// The same when the index was last asked for more than an hour ago: the instance manager coming into view.
    pub fn recheck_releases(&mut self) {
        if !self.demo && self.releases_asked.is_some_and(|at| at.elapsed() > std::time::Duration::from_secs(3600)) {
            self.check_releases();
        }
    }

    /// Runs `f` on a thread of its own with a handle to post back.
    pub fn spawn(&self, f: impl FnOnce(Task) + Send + 'static) {
        let task = self.task();
        std::thread::spawn(move || f(task));
    }

    /// Runs what other threads posted. Answers whether there was any.
    pub fn tick(&mut self) -> bool {
        let work: Vec<Work> = std::mem::take(&mut *self.inbox.lock().unwrap_or_else(|p| p.into_inner()));
        let any = !work.is_empty();
        for w in work {
            w(self);
        }
        any
    }

    /// Runs `f` with tab `tab` as `graph` (swapped in for the call when it is parked). `None` when the tab is gone.
    pub fn in_tab<R>(&mut self, tab: u64, f: impl FnOnce(&mut App) -> R) -> Option<R> {
        if self.graph.tab == tab {
            return Some(f(self));
        }
        // (the tab in view waits among the parked ones meanwhile, where the call can see it)
        let mut g = self.parked.remove(&tab)?;
        std::mem::swap(&mut self.graph, &mut g);
        let shown = g.tab;
        self.parked.insert(shown, g);
        let r = f(self);
        if let Some(mut back) = self.parked.remove(&shown) {
            std::mem::swap(&mut self.graph, &mut back);
            self.parked.insert(tab, back);
        }
        Some(r)
    }

    pub fn theme(&self) -> fluent::Theme {
        let dark = match self.saved.theme.as_str() {
            "light" => false,
            "dark" => true,
            _ => self.system_dark,
        };
        if dark { fluent::Theme::dark() } else { fluent::Theme::light() }
    }

    /// The grid nodes snap to (0 = off).
    pub fn grid(&self) -> f32 {
        if self.saved.grid_snap { self.saved.grid_size.max(2.0) } else { 0.0 }
    }

    pub fn text(&mut self, page: Page) -> &mut PageText {
        self.saved.pages.entry(page).or_insert_with(|| PageText::for_page(page))
    }

    pub fn text_of(&self, page: Page) -> PageText {
        self.saved.pages.get(&page).cloned().unwrap_or_else(|| PageText::for_page(page))
    }

    pub fn media(&mut self, page: Page) -> &mut Media {
        self.media.entry(page).or_insert_with(Media::fresh)
    }

    pub fn outputs_dir(&self) -> PathBuf {
        self.data_dir.join("outputs")
    }

    pub fn inputs_dir(&self) -> PathBuf {
        self.data_dir.join("inputs")
    }

    /// Where what is only shown goes (emptied at start).
    pub fn temp_dir(&self) -> PathBuf {
        crate::outputs::temp_dir(&self.data_dir)
    }

    pub fn instance(&self, id: u64) -> Option<&Instance> {
        self.saved.instances.iter().find(|i| i.id == id)
    }

    pub fn instance_mut(&mut self, id: u64) -> Option<&mut Instance> {
        self.saved.instances.iter_mut().find(|i| i.id == id)
    }

    /// The open instance.
    pub fn current(&self) -> Option<&Instance> {
        self.open.and_then(|id| self.instance(id))
    }

    pub fn instance_name(&self) -> String {
        self.current().map(|i| i.name.clone()).unwrap_or_default()
    }

    /// Opens the instance: its tabs load (the active one into view); connecting is the caller's.
    pub fn load_instance(&mut self, id: u64) {
        let Some(inst) = self.instance(id).cloned() else {
            return;
        };
        let mut inst = inst;
        if inst.tabs.is_empty() {
            let tab = self.new_id();
            inst.tabs.push(TabMeta { id: tab, title: "工作流".into(), saved: String::new(), saved_mark: 0 });
            inst.active_tab = tab;
        }
        if !inst.tabs.iter().any(|t| t.id == inst.active_tab) {
            inst.active_tab = inst.tabs[0].id;
        }
        self.open = Some(id);
        if let Some(i) = self.instance_mut(id) {
            *i = inst.clone();
        }
        let fallback = {
            let mut l = legacy().lock().unwrap_or_else(|p| p.into_inner());
            match l.get(&self.data_dir) {
                Some((i, _)) if *i == id => l.remove(&self.data_dir).map(|(_, p)| p),
                _ => None,
            }
        };
        self.parked.clear();
        for (k, t) in inst.tabs.iter().enumerate() {
            let g = crate::graph::load_tab(self, id, t.id, if k == 0 { fallback.as_deref() } else { None });
            if t.id == inst.active_tab {
                self.graph = g;
            } else {
                self.parked.insert(t.id, g);
            }
        }
        self.save();
    }

    /// Lets go of the instance's tabs (saved first) and of its connection; its backend keeps running (the caller
    /// stops it).
    pub fn unload_instance(&mut self) {
        crate::graph::close_editor(self);
        crate::graph::stop(self);
        crate::graph::save(self);
        let tabs: Vec<u64> = self.parked.keys().copied().collect();
        for t in tabs {
            self.in_tab(t, |app| {
                crate::graph::stop(app);
                crate::graph::save(app);
            });
        }
        let mut graphs: Vec<Graph> = self.parked.drain().map(|(_, g)| g).collect();
        graphs.push(std::mem::take(&mut self.graph));
        for g in graphs {
            for n in g.nodes {
                crate::graph::release_node(self, n);
            }
        }
        crate::conn::shutdown(self);
        self.conn = Conn::default();
        self.save();
        self.open = None;
    }

    /// The open instance closes: it lets go of everything and (`stop`) stops on its machine, as ComfyUI's server goes
    /// with its window.
    pub fn close_instance(&mut self, stop: bool) {
        self.sync();
        let s = self.conn_settings();
        if self.open.is_some() && s.is_none() {
            // (the instance was deleted: its workflows are gone, nothing to write)
            self.graph.loaded = false;
            for g in self.parked.values_mut() {
                g.loaded = false;
            }
        }
        if self.open.is_some() {
            self.unload_instance();
        } else {
            self.save();
        }
        if let Some(s) = s.filter(|_| stop && !self.demo) {
            crate::conn::stop_instance(s);
        }
    }

    /// Writes the settings, and hands them to the other `App`s of the data folder.
    pub fn save(&mut self) {
        if self.demo {
            return;
        }
        {
            let mut g = global().lock().unwrap_or_else(|p| p.into_inner());
            let e = g.entry(self.data_dir.clone()).or_insert_with(|| (0, Saved::default()));
            e.0 += 1;
            e.1 = self.saved.clone();
            self.seen = e.0;
        }
        let Ok(bytes) = serde_json::to_vec_pretty(&self.saved) else { return };
        write_later(self.data_dir.join("settings.json"), bytes, Vec::new());
    }
}

/// The settings every `App` of a data folder shares (tests make apps of their own folders): the change
/// count, and the settings as the last save left them.
fn global() -> &'static Mutex<HashMap<PathBuf, (u64, Saved)>> {
    static G: std::sync::OnceLock<Mutex<HashMap<PathBuf, (u64, Saved)>>> = std::sync::OnceLock::new();
    G.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The workflow of settings from before instances (one graph), by data folder: the instance made of them, its file
/// (its first tab, the first time the instance opens).
fn legacy() -> &'static Mutex<HashMap<PathBuf, (u64, PathBuf)>> {
    static L: std::sync::OnceLock<Mutex<HashMap<PathBuf, (u64, PathBuf)>>> = std::sync::OnceLock::new();
    L.get_or_init(|| Mutex::new(HashMap::new()))
}

/// What the file writer does, in the order asked.
enum FileJob {
    Write(PathBuf, Vec<u8>, Vec<(PathBuf, Vec<u8>)>),
    Move(PathBuf, PathBuf),
    Flush(std::sync::mpsc::Sender<()>),
}

/// The one thread that writes the settings and the workflows: saves and moves happen in the order they were asked
/// for, so an older save never lands over a newer one.
fn writer() -> std::sync::mpsc::Sender<FileJob> {
    static TX: std::sync::OnceLock<Mutex<std::sync::mpsc::Sender<FileJob>>> = std::sync::OnceLock::new();
    TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<FileJob>();
        std::thread::Builder::new()
            .name("korat-writer".into())
            .spawn(move || {
                for job in rx {
                    match job {
                        FileJob::Write(path, bytes, extra) => {
                            for (p, b) in extra {
                                if let Some(dir) = p.parent() {
                                    let _ = std::fs::create_dir_all(dir);
                                }
                                if !p.exists() {
                                    let _ = std::fs::write(p, b);
                                }
                            }
                            if let Some(dir) = path.parent() {
                                let _ = std::fs::create_dir_all(dir);
                            }
                            let tmp = path.with_extension("tmp");
                            if std::fs::write(&tmp, bytes).is_ok() {
                                let _ = std::fs::rename(&tmp, &path);
                            }
                        }
                        FileJob::Move(from, to) => {
                            if let Some(dir) = to.parent() {
                                let _ = std::fs::create_dir_all(dir);
                            }
                            let _ = std::fs::rename(&from, &to);
                        }
                        FileJob::Flush(done) => {
                            let _ = done.send(());
                        }
                    }
                }
            })
            .expect("the writer thread");
        Mutex::new(tx)
    })
    .lock()
    .unwrap_or_else(|p| p.into_inner())
    .clone()
}

/// Writes `bytes` to `path` (and the `extra` files first, when missing), after every save asked for before.
pub fn write_later(path: PathBuf, bytes: Vec<u8>, extra: Vec<(PathBuf, Vec<u8>)>) {
    let _ = writer().send(FileJob::Write(path, bytes, extra));
}

/// Moves the file `path` to `to`, after the saves of it asked for before.
pub fn move_later(path: PathBuf, to: PathBuf) {
    let _ = writer().send(FileJob::Move(path, to));
}

/// Waits (a while at most) until everything asked of the writer is on disk.
pub fn flush_writes() {
    let (tx, rx) = std::sync::mpsc::channel();
    if writer().send(FileJob::Flush(tx)).is_ok() {
        let _ = rx.recv_timeout(std::time::Duration::from_secs(5));
    }
}

/// Where the app keeps its settings, workflows, inputs and outputs.
pub fn data_dir() -> PathBuf {
    if let Some(d) = std::env::var_os("KORAT_APP_DIR") {
        return PathBuf::from(d);
    }
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."));
    let (dir, old) = if cfg!(target_os = "macos") {
        (home.join("Library/Application Support/Korat"), home.join("Library/Application Support/MewfyUI"))
    } else if cfg!(windows) {
        let base = std::env::var_os("APPDATA").map(PathBuf::from).unwrap_or(home);
        (base.join("Korat"), base.join("MewfyUI"))
    } else {
        let base = std::env::var_os("XDG_DATA_HOME").map(PathBuf::from).unwrap_or_else(|| home.join(".local/share"));
        (base.join("korat"), base.join("mewfyui"))
    };
    // (the app was called MewfyUI before: its folder moves over once)
    if !dir.exists() && old.is_dir() {
        let _ = std::fs::rename(&old, &dir);
    }
    dir
}

/// A file name that keeps only safe characters.
pub fn safe_name(s: &str) -> String {
    s.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' { c } else { '_' }).collect()
}

pub fn is_image(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| ["png", "jpg", "jpeg", "webp", "bmp", "gif"].contains(&e.to_ascii_lowercase().as_str()))
}
