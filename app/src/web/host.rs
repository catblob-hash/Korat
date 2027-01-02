//! The server's own `App`: it has the instance open, keeps the connection to its backend and runs the workflows the page hands it, with no
//! window and whether or not a page is there. What it has to say goes to the page through the [`Hub`].

use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{RecvTimeoutError, sync_channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use serde_json::{Map, Value, json};

use super::serve::watch::Watch;
use crate::app::{App, Task};
use crate::conn::{ConnSettings, Link, Mode};
use crate::graph::{self, mirror};
use crate::{instances, nodes, services};

/// How much waits for a page that is not listening; past it, it is told everything anew.
const MOST_WAITING: usize = 32 << 20;

/// What the page is told: each word once, in order, by a number, so that a connection that broke goes on where it was.
#[derive(Default)]
pub struct Told {
    /// The page that is let in (one at a time: the last to come), and those before it.
    session: u64,
    gone: Vec<u64>,
    words: VecDeque<(u64, Arc<str>)>,
    weight: usize,
    /// The last word's number, and the first this page is to hear.
    last: u64,
    start: u64,
    conn: Value,
    tabs: BTreeMap<u64, BTreeMap<String, Value>>,
}

pub struct Hub {
    told: Mutex<Told>,
    more: Condvar,
    pub watch: Mutex<Watch>,
}

/// What there is for a page that listens.
pub enum After {
    /// (some of what was said before is gone: the files have to be told anew)
    Words(Vec<(u64, Arc<str>)>, bool),
    /// Another page came in after it.
    Moved,
    /// It is a page of a server that was here before.
    Stranger,
}

impl Hub {
    pub fn new(watch: Watch) -> Self {
        Self { told: Mutex::default(), more: Condvar::new(), watch: Mutex::new(watch) }
    }

    fn lock(&self) -> MutexGuard<'_, Told> {
        self.told.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Tells the page something.
    pub fn say(&self, what: &Value) {
        push(&mut self.lock(), what);
        self.more.notify_all();
    }

    /// Tells the page which files changed, when any did.
    pub fn files(&self) {
        // (one at a time, so that the page hears of them in the order they changed)
        let mut watch = self.watch.lock().unwrap_or_else(|p| p.into_inner());
        let lines = watch.changed();
        if !lines.is_empty() {
            self.say(&json!({"files": lines}));
        }
    }

    /// A page comes in: whoever was there goes. Its number.
    pub fn enter(&self) -> u64 {
        let mut t = self.lock();
        let was = std::mem::replace(&mut t.session, fastrand::u64(1..1 << 52));
        t.gone.push(was);
        anew(&mut t);
        let n = t.session;
        drop(t);
        self.more.notify_all();
        n
    }

    /// What there is to say after word `last` (none heard yet: 0), waiting a while for something.
    pub fn after(&self, session: u64, last: u64) -> After {
        let mut t = self.lock();
        let until = Instant::now() + Duration::from_secs(15);
        loop {
            if t.session != session {
                return if t.gone.contains(&session) { After::Moved } else { After::Stranger };
            }
            let from = if last == 0 { t.start } else { last + 1 };
            if t.words.front().is_some_and(|w| w.0 > from) {
                anew(&mut t);
                return After::Words(t.words.iter().cloned().collect(), true);
            }
            let new: Vec<_> = t.words.iter().filter(|w| w.0 >= from).cloned().collect();
            let left = until.saturating_duration_since(Instant::now());
            if !new.is_empty() || left.is_zero() {
                return After::Words(new, false);
            }
            t = self.more.wait_timeout(t, left).unwrap_or_else(|p| p.into_inner()).0;
        }
    }

    fn conn(&self, now: Value) {
        let mut t = self.lock();
        if t.conn != now {
            t.conn = now.clone();
            push(&mut t, &json!({"conn": now}));
            drop(t);
            self.more.notify_all();
        }
    }

    /// How the runs of the tabs go: what is not as it was told last.
    fn tabs(&self, now: BTreeMap<u64, BTreeMap<String, Value>>) {
        if self.lock().tabs == now {
            return;
        }
        // (files it speaks of are there for the page first)
        self.files();
        let mut t = self.lock();
        let mut all = Map::new();
        let none = BTreeMap::new();
        for tab in t.tabs.keys().chain(now.keys()).copied().collect::<std::collections::BTreeSet<_>>() {
            let (was, is) = (t.tabs.get(&tab).unwrap_or(&none), now.get(&tab).unwrap_or(&none));
            let mut pieces: Map<String, Value> = is.iter().filter(|(k, v)| was.get(*k) != Some(v)).map(|(k, v)| (k.clone(), v.clone())).collect();
            pieces.extend(was.keys().filter(|k| !is.contains_key(*k)).map(|k| (k.clone(), Value::Null)));
            if !pieces.is_empty() {
                all.insert(tab.to_string(), Value::Object(pieces));
            }
        }
        t.tabs = now;
        push(&mut t, &json!({"tabs": all}));
        drop(t);
        self.more.notify_all();
    }
}

fn push(t: &mut Told, what: &Value) {
    let words: Arc<str> = what.to_string().into();
    t.last += 1;
    t.weight += words.len();
    let n = t.last;
    t.words.push_back((n, words));
    while t.weight > MOST_WAITING {
        let Some((_, w)) = t.words.pop_front() else { break };
        t.weight -= w.len();
    }
}

/// How everything stands, for a page that knows nothing.
fn anew(t: &mut Told) {
    (t.words, t.weight, t.start) = (VecDeque::new(), 0, t.last + 1);
    let (conn, tabs) = (t.conn.clone(), t.tabs.clone());
    if conn.is_object() {
        push(t, &json!({"conn": conn}));
    }
    let all: Map<String, Value> = tabs.into_iter().map(|(tab, pieces)| (tab.to_string(), Value::Object(pieces.into_iter().collect()))).collect();
    push(t, &json!({"tabs": all}));
}

// ---------------------------------------------------------------- the app

/// The app at work, on a thread of its own.
pub struct Host {
    pub task: Task,
    /// The instance it has open, of the settings.
    pub instance: u64,
    data: PathBuf,
}

/// Starts it on the settings in `data`: the instance named `name`, else the first there is on this machine, else a new one.
pub fn start(data: PathBuf, name: Option<String>, hub: Arc<Hub>) -> Result<Host, String> {
    let (up, ready) = std::sync::mpsc::channel();
    let dir = data.clone();
    std::thread::Builder::new()
        .name("korat-app".into())
        .spawn(move || {
            let (tx, rx) = sync_channel::<()>(1);
            let mut app = App::new(dir, Arc::new(move || _ = tx.try_send(())));
            nodes::start(&mut app);
            let id = instance(&mut app, &there(name));
            crate::app::flush_writes();
            app.guest = true;
            app.home = false;
            instances::open(&mut app, id);
            if up.send((app.task(), id)).is_err() {
                return;
            }
            run(app, &rx, &hub);
        })
        .map_err(|e| e.to_string())?;
    let (task, instance) = ready.recv().map_err(|_| "the app did not start".to_owned())?;
    Ok(Host { task, instance, data })
}

/// The instance the page has: the one of the settings whose backend is on this machine (`there`: the instances it has). With another backend
/// there than the last time, or the first one, the instance goes on with it: its workflows stay where they are.
fn instance(app: &mut App, there: &[String]) -> u64 {
    let still = |c: &ConnSettings| if c.engine() { there.contains(&c.name) } else { there.is_empty() };
    let here = || app.saved.instances.iter().filter(|i| i.conn.mode != Mode::Ssh);
    if let Some(i) = here().find(|i| still(&i.conn)) {
        return i.id;
    }
    let mut conn = there.first().map_or_else(ConnSettings::no_engine, |name| ConnSettings { mode: Mode::Local, name: name.clone(), ..ConnSettings::default() });
    if let Some(id) = here().next().map(|i| i.id) {
        conn.identify(&app.data_dir, id);
        if let Some(i) = app.saved.instances.iter_mut().find(|i| i.id == id) {
            i.conn = conn;
        }
        app.save();
        return id;
    }
    let name = if conn.name.is_empty() { "Korat".into() } else { conn.name.clone() };
    instances::add(app, name, conn)
}

/// The instances this machine's backend home has, by name (`name`: that one alone).
fn there(name: Option<String>) -> Vec<String> {
    if let Some(n) = name.or_else(|| std::env::var_os("KORAT_STUDIO").map(|_| "korat".into())) {
        return vec![n];
    }
    let dir = crate::local::home(&ConnSettings::default()).join("instances");
    // Prefer installed model backends. A bundled instance created last time is still the fallback.
    let mut all: Vec<String> = std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "toml"))
        .filter(|p| !std::fs::read_to_string(p).is_ok_and(|s| s.lines().any(|l| l.trim() == "no_engine = true")))
        .filter_map(|p| Some(p.file_stem()?.to_str()?.to_owned())).collect();
    all.sort();
    all
}

fn run(mut app: App, woken: &std::sync::mpsc::Receiver<()>, hub: &Hub) {
    let mut times = 0u64;
    let mut online: Option<String> = None;
    loop {
        // (progress comes many times a second: a few of them at once)
        match woken.recv_timeout(Duration::from_secs(2)) {
            Ok(()) => std::thread::sleep(Duration::from_millis(15)),
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return,
        }
        app.sync();
        app.tick();
        services::look(&mut app);
        // (nothing is drawn here)
        fluent::gpu::forget_queued();
        crate::pics::sweep();
        for tab in tabs(&app) {
            // (`failed`: a run's end, which the page's queue says where it is open)
            let note = app.in_tab(tab, |app| app.graph.note.take().map(|note| (app.graph.done.first().is_some_and(|d| d.wrong.is_some() && d.told() == note), note)));
            if let Some((failed, note)) = note.flatten() {
                hub.say(&json!({"note": note, "failed": failed}));
            }
        }
        let base = app.conn.endpoint.as_ref().filter(|_| app.conn.link == Link::Online).map(|e| e.base.clone());
        if base.is_some() && base != online || base.is_some() && online.is_none() {
            times += 1;
        }
        online.clone_from(&base);
        let (link, words) = match &app.conn.link {
            Link::Idle => ("idle", ""),
            Link::Connecting => ("connecting", ""),
            Link::Online => ("online", ""),
            Link::NeedsSetup(e) => ("setup", e.as_str()),
            Link::Down(e) => ("down", e.as_str()),
        };
        hub.conn(json!({"link": link, "words": words, "base": base, "times": times, "opened": app.opened, "version": app.conn.backend_version, "log": app.conn.log}));
        let mut all = BTreeMap::new();
        for tab in tabs(&app) {
            if let Some(state) = app.in_tab(tab, |app| (app.graph.loaded && !app.graph.fresh).then(|| mirror::state(app))).flatten() {
                all.insert(tab, state);
            }
        }
        // (the pictures of steps go once each, apart from what is told again to a page that comes)
        let seen: Vec<(u64, u64, u64)> = all.iter().flat_map(|(tab, s)| s.iter().filter_map(move |(k, v)| Some((*tab, k.strip_prefix("j:")?.parse().ok()?, v["seen"].as_u64()?)))).collect();
        hub.tabs(all);
        for (tab, job, no) in seen {
            thread_local!(static LAST: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) });
            if LAST.replace((job, no)) != (job, no)
                && let Some((_, picture)) = app.in_tab(tab, |app| mirror::seen(app, job)).flatten()
            {
                hub.say(&json!({"seen": picture, "tab": tab, "job": job}));
            }
        }
    }
}

fn tabs(app: &App) -> Vec<u64> {
    std::iter::once(app.graph.tab).chain(app.parked.keys().copied()).filter(|t| *t != 0).collect()
}

impl Host {
    /// Has the app do something, and waits for what comes of it.
    fn ask<T: Send + 'static>(&self, f: impl FnOnce(&mut App) -> T + Send + 'static) -> Result<T, String> {
        let (tx, rx) = std::sync::mpsc::channel();
        self.task.post(move |app| drop(tx.send(f(app))));
        rx.recv_timeout(Duration::from_secs(20)).map_err(|_| "the server is busy".to_owned())
    }

    /// Runs tab `tab`, whose workflow is `workflow` now.
    pub fn run(&self, tab: u64, workflow: Vec<u8>, targets: Vec<u64>, force: Option<u64>) -> Result<(), String> {
        self.ask(move |app| {
            mirror::adopt(app, tab, &workflow)?;
            app.in_tab(tab, |app| mirror::run_as_asked(app, &targets, force)).ok_or_else(|| "the tab is gone".to_owned())
        })?
    }

    pub fn stop(&self, tab: u64) -> Result<(), String> {
        self.ask(move |app| _ = app.in_tab(tab, graph::stop))
    }

    pub fn clear(&self, tab: u64) -> Result<(), String> {
        self.ask(move |app| _ = app.in_tab(tab, graph::clear_queue))
    }

    pub fn withdraw(&self, tab: u64, no: u64) -> Result<(), String> {
        self.ask(move |app| _ = app.in_tab(tab, |app| graph::withdraw(app, no)))
    }

    pub fn forget(&self, tab: u64) -> Result<(), String> {
        self.ask(move |app| _ = app.in_tab(tab, graph::clear_done))
    }

    pub fn connect(&self) -> Result<(), String> {
        self.ask(crate::conn::connect)
    }

    /// The page wrote a file: what of it the app goes by.
    pub fn written(&self, path: &Path) {
        if path == self.data.join("settings.json") {
            let path = path.to_owned();
            self.task.post(move |app| settings(app, &path));
            return;
        }
        let tabs = self.data.join("workflows").join(self.instance.to_string());
        if path.parent() == Some(&tabs)
            && let Some(tab) = path.file_name().and_then(|n| n.to_str()).and_then(|n| n.strip_suffix(".json")).and_then(|n| n.parse().ok())
            && let Ok(bytes) = std::fs::read(path)
        {
            self.task.post(move |app| {
                // (one that is not there yet, or no longer: it is taken when it is run)
                if app.graph.tab == tab || app.parked.contains_key(&tab) {
                    let _ = mirror::adopt(app, tab, &bytes);
                }
            });
        }
    }
}

/// The settings as the page wrote them. Tabs that were closed go, with their runs.
fn settings(app: &mut App, path: &Path) {
    let Some(new) = std::fs::read(path).ok().and_then(|b| serde_json::from_slice::<crate::app::Saved>(&b).ok()) else { return };
    let open: Vec<u64> = new.instances.iter().find(|i| app.open == Some(i.id)).map(|i| i.tabs.iter().map(|t| t.id).collect()).unwrap_or_default();
    app.saved = new;
    crate::i18n::set(crate::i18n::of_setting(&app.saved.lang));
    for tab in tabs(app).into_iter().filter(|t| !open.contains(t)) {
        app.in_tab(tab, |app| {
            graph::clear_queue(app);
            graph::stop(app);
        });
        // (the one in view stays as it is, empty: something has to be)
        if let Some(g) = app.parked.remove(&tab) {
            g.nodes.into_iter().for_each(|n| graph::release_node(app, n));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_workflows_stay_whatever_backend_the_machine_has() {
        let dir = std::env::temp_dir().join(format!("korat-web-host-{:016x}", fastrand::u64(..)));
        let mut app = App::new(dir.clone(), Arc::new(|| {}));
        let conn = |app: &App, id| app.saved.instances.iter().find(|i| i.id == id).map(|i| (i.conn.engine(), i.conn.name.clone())).unwrap();
        // none, then one is installed, then it is another one's name
        let id = instance(&mut app, &[]);
        let bundled = conn(&app, id);
        assert!(!bundled.0 && !bundled.1.is_empty());
        assert_eq!((instance(&mut app, &["korat".into()]), conn(&app, id)), (id, (true, "korat".into())));
        assert_eq!((instance(&mut app, &["a".into(), "korat".into()]), conn(&app, id)), (id, (true, "korat".into())));
        assert_eq!((instance(&mut app, &["other".into()]), conn(&app, id)), (id, (true, "other".into())));
        assert_eq!((instance(&mut app, &[]), conn(&app, id), app.saved.instances.len()), (id, bundled, 1));
        crate::app::flush_writes();
        let _ = std::fs::remove_dir_all(dir);
    }
}
