//! The picture and video models: what is known of them is not here but in a crate of its own (plugins/official/picture-and-video, `korat_pictures`), which asks for everything it needs through one trait
//! (`korat_pictures::host::Host`). This is that trait for a node of a graph: the engine's commands and the works that wait for a program (pictures/works.rs) are done by the job itself, which may be
//! cancelled at any moment; the model folders, pictures and masks are at hand on the thread the crate runs on ([`Folders`] has the folders alone, for who only asks what a file is).
//!
//! What its nodes hand each other nobody here looks into: [`Held`].

use crate::graph::{Ctx, EVal, Inputs, Item, Names};
use crate::instance::Instance;
use crate::models::{self, ModelDirs};
use crate::state::App;
use anyhow::{anyhow, bail, Result};
use futures_util::stream::{FuturesUnordered, StreamExt};
use image::RgbaImage;
use korat_pictures::files::Info;
use korat_pictures::graph::{self as nodes, Wire};
use korat_pictures::host::{self, Header, Host, Listed};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use tokio::sync::mpsc;

mod works;

#[cfg(all(test, unix))]
mod film_tests;
#[cfg(test)]
#[path = "../../plugins/official/picture-and-video/testdata/fixtures.rs"]
mod fixtures;
#[cfg(test)]
mod published_tests;

// ------------------------------------------------------------------ what is held

/// What goes over a wire between two of the crate's nodes: what it is, what is said of it, and the things that names, which stay as long as it does.
pub struct Held {
    pub of: &'static str,
    about: Value,
    holds: Vec<(u64, Thing)>,
}

impl Held {
    /// As the messages call it.
    pub fn kind(&self) -> &'static str {
        nodes::HELD.iter().find(|k| k.0 == self.of).map_or("something else", |k| k.1)
    }
}

/// A thing the crate knows by its number.
#[derive(Clone)]
pub(crate) enum Thing {
    Picture(Arc<RgbaImage>),
    /// a mask's weights, a value a pixel
    Weights(Arc<Vec<f32>>, u32, u32),
    /// a value of the engine's
    Value(Arc<EVal>),
    /// values by what was written beside them
    Notes(Arc<Mutex<HashMap<String, Arc<EVal>>>>),
    /// a film, a sound or another file, of a node's or a front end's
    File(Item),
    /// a file or a folder of a job's, gone with its last holder
    #[allow(dead_code)]
    Kept(Arc<Kept>),
    Scene(Arc<crate::exr::Scene>),
    Runs(Arc<crate::vision::segment::Runs>),
    Bytes(Arc<Vec<u8>>),
}

pub(crate) struct Kept(pub PathBuf);

impl Drop for Kept {
    fn drop(&mut self) {
        let _ = if self.0.is_dir() { std::fs::remove_dir_all(&self.0) } else { std::fs::remove_file(&self.0) };
    }
}

/// The numbers are the process's: what a node made has the same one in the next.
static NEXT: AtomicU64 = AtomicU64::new(1);

// ------------------------------------------------------------------ the model folders

/// The model folders as the crate sees them.
#[derive(Clone, Default)]
pub struct Folders {
    dirs: Option<ModelDirs>,
    /// where the tokenizers are that no model file carries
    words: PathBuf,
}

impl Folders {
    pub fn of(inst: &Instance) -> Self {
        Self { dirs: Some(inst.dirs()), words: inst.data_path() }
    }

    pub fn at(dirs: &ModelDirs) -> Self {
        Self { dirs: Some(dirs.clone()), words: PathBuf::new() }
    }

    /// The tokenizers' folder alone.
    pub fn words(at: &Path) -> Self {
        Self { dirs: None, words: at.to_owned() }
    }
}

/// Does `f`, which asks the crate, with these folders at hand.
pub fn with<T>(at: Folders, f: impl FnOnce() -> T) -> T {
    let h: Arc<dyn Host> = Arc::new(at);
    host::with(&h, f)
}

/// ... where a file alone is asked about.
pub fn asked<T>(f: impl FnOnce() -> T) -> T {
    with(Folders::default(), f)
}

fn nobody<T>() -> Result<T> {
    bail!("nothing runs here")
}

impl Host for Folders {
    fn send(&self, _: Value) -> Result<u64> {
        nobody()
    }
    fn wait(&self, _: u64) -> Result<Value> {
        nobody()
    }
    fn stopped(&self) -> Result<()> {
        Ok(())
    }
    fn tell(&self, _: Value) {}
    fn name(&self, what: &str) -> String {
        what.to_owned()
    }
    fn work(&self, what: &str, _: &[u64], how: Value) -> Result<host::Thing> {
        match what {
            // (a family that is none of the crate's)
            "family" => Ok(host::Thing { id: 0, about: json!({"name": crate::instance::family_name(how["name"].as_str().unwrap_or(""))}) }),
            _ => nobody(),
        }
    }
    fn bytes(&self, _: u64) -> Result<Vec<u8>> {
        nobody()
    }
    fn keep(&self, _: Vec<u8>, _: u32, _: u32) -> Result<host::Thing> {
        nobody()
    }
    fn let_go(&self, _: u64) {}
    fn scratch(&self, name: &str) -> PathBuf {
        name.into()
    }
    fn write(&self, _: &Path, _: &[u8]) -> Result<()> {
        nobody()
    }
    fn remove(&self, _: &Path) {}
    fn files(&self, list: &str) -> Vec<Listed> {
        self.dirs.iter().flat_map(|d| d.entries(list)).map(|(_, d, n)| Listed { path: d.join(&n), name: n }).collect()
    }
    fn find(&self, list: &str, name: &str) -> Option<PathBuf> {
        self.dirs.as_ref()?.resolve(list, name)
    }
    fn folders(&self, list: &str) -> Vec<PathBuf> {
        self.dirs.as_ref().map(|d| d.folders(list)).unwrap_or_default()
    }
    fn beside(&self, folder: &Path) -> Vec<PathBuf> {
        crate::packed::list(folder).into_iter().filter(|p| crate::packed::is_file(p)).collect()
    }
    fn is_folder(&self, path: &Path) -> bool {
        path.is_dir()
    }
    fn size(&self, file: &Path) -> Option<u64> {
        crate::packed::is_file(crate::one_file::file(file)).then(|| models::model_bytes(file))
    }
    fn header(&self, file: &Path) -> Option<Arc<Header>> {
        models::head(file)
    }
    fn long(&self, file: &Path, key: &str) -> Option<Value> {
        models::read_gguf(file, &[key])?.kv.remove(key)
    }
    fn known(&self, file: &Path) -> Info {
        models::classify(file).known()
    }
    fn read(&self, file: &Path, tensor: Option<&str>) -> Result<Vec<u8>> {
        match tensor {
            Some(t) => models::tensor_bytes(file, t).ok_or_else(|| anyhow!("{} has no {t}", file.display())),
            None => Ok(std::fs::read(file)?),
        }
    }
    fn eyes(&self, file: &Path) -> bool {
        models::mmproj_for(file).is_some()
    }
    fn tokenizer(&self, name: &str) -> PathBuf {
        self.words.join(format!("{name}_tokenizer.json"))
    }
}

// ------------------------------------------------------------------ a node at work

/// What the thread asks of its job, and where it waits for the answer.
enum Ask {
    Engine(Value, Answer<Value>),
    Work { what: String, on: Vec<Thing>, how: Value, to: Answer<works::Made> },
}
type Answer<T> = std::sync::mpsc::Sender<Result<T>>;

struct Job {
    at: Folders,
    app: Arc<App>,
    names: Names,
    flag: Arc<std::sync::atomic::AtomicBool>,
    asks: mpsc::UnboundedSender<Ask>,
    things: Mutex<HashMap<u64, Thing>>,
    sent: Mutex<HashMap<u64, std::sync::mpsc::Receiver<Result<Value>>>>,
}

impl Job {
    fn hold(&self, t: Thing) -> u64 {
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        self.things.lock().unwrap().insert(id, t);
        id
    }

    fn thing(&self, id: u64) -> Result<Thing> {
        self.things.lock().unwrap().get(&id).cloned().ok_or_else(|| anyhow!("thing {id} is gone"))
    }

    /// (who does not answer is a job that is over)
    fn answered<T>(r: std::sync::mpsc::Receiver<Result<T>>) -> Result<T> {
        r.recv().map_err(|_| anyhow!("cancelled"))?
    }

    fn ask(&self, a: Ask) -> Result<()> {
        self.asks.send(a).map_err(|_| anyhow!("cancelled"))
    }

    /// An item of a wire as the crate has it.
    fn wire(&self, it: &Item) -> Wire {
        let file = |it: &Item| self.hold(Thing::File(it.clone()));
        match it {
            Item::Held(h) => {
                let mut g = self.things.lock().unwrap();
                h.holds.iter().for_each(|(id, t)| { g.insert(*id, t.clone()); });
                Wire::Held { of: h.of, about: h.about.clone(), holds: h.holds.iter().map(|h| h.0).collect() }
            }
            Item::Clip(f) => Wire::Held { of: nodes::TEXT_ENCODER.0, about: json!({"path": f.path, "precision": f.precision}), holds: Vec::new() },
            Item::Image(im) => Wire::Image { id: self.hold(Thing::Picture(im.clone())), w: im.width(), h: im.height() },
            Item::Text(t) => Wire::Text(t.clone()),
            Item::Media(s) => Wire::Media { id: file(it), mime: s.strip_prefix("data:").and_then(|s| s.split([';', ',']).next()).unwrap_or("").to_owned() },
            Item::Video(o) => Wire::Video { id: file(it), mime: o.mime.to_owned() },
            Item::File(o) => Wire::File { id: file(it), mime: o.mime.to_owned() },
            o => Wire::Other(o.kind().to_owned()),
        }
    }

    fn item(&self, w: Wire) -> Result<Item> {
        let file = |id: u64| match self.thing(id)? {
            Thing::File(it) => Ok(it),
            _ => bail!("not a file"),
        };
        Ok(match w {
            Wire::Held { of, about, holds } => Item::Held(Arc::new(Held { of, about, holds: holds.into_iter().map(|id| Ok((id, self.thing(id)?))).collect::<Result<_>>()? })),
            Wire::Image { id, .. } => match self.thing(id)? {
                Thing::Picture(im) => Item::Image(im),
                _ => bail!("not a picture"),
            },
            Wire::Text(t) => Item::Text(t),
            Wire::Media { id, .. } => file(id)?,
            // (what was made is a file to the crate: here it says which kind of one)
            Wire::Video { id, .. } => match file(id)? {
                Item::File(o) => Item::Video(o),
                it => it,
            },
            Wire::File { id, .. } => file(id)?,
            Wire::Other(k) => bail!("a node made {k}"),
        })
    }
}

impl Host for Job {
    fn send(&self, command: Value) -> Result<u64> {
        let (tx, rx) = std::sync::mpsc::channel();
        self.ask(Ask::Engine(command, tx))?;
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        self.sent.lock().unwrap().insert(id, rx);
        Ok(id)
    }
    fn wait(&self, sent: u64) -> Result<Value> {
        let rx = self.sent.lock().unwrap().remove(&sent).ok_or_else(|| anyhow!("nothing was sent as {sent}"))?;
        Self::answered(rx)
    }
    fn stopped(&self) -> Result<()> {
        if self.flag.load(Ordering::SeqCst) { bail!("cancelled") } else { Ok(()) }
    }
    fn tell(&self, event: Value) {
        // (a job that is let go of says nothing more, though this thread still finds out)
        if self.stopped().is_ok() {
            self.names.tell(&self.app, event);
        }
    }
    fn name(&self, what: &str) -> String {
        self.names.new_id(what)
    }
    fn work(&self, what: &str, on: &[u64], how: Value) -> Result<host::Thing> {
        let on: Vec<Thing> = on.iter().map(|id| self.thing(*id)).collect::<Result<_>>()?;
        let made = match works::at_once(self, what, &on, &how)? {
            Some(m) => m,
            None if what == "family" => return self.at.work(what, &[], how),
            None => {
                let (tx, rx) = std::sync::mpsc::channel();
                self.ask(Ask::Work { what: what.to_owned(), on, how, to: tx })?;
                Self::answered(rx)?
            }
        };
        Ok(host::Thing { id: made.0.map_or(0, |t| self.hold(t)), about: made.1 })
    }
    fn bytes(&self, thing: u64) -> Result<Vec<u8>> {
        Ok(match self.thing(thing)? {
            Thing::Picture(im) => im.as_raw().clone(),
            Thing::Weights(w, ..) => w.iter().flat_map(|v| v.to_le_bytes()).collect(),
            Thing::Runs(r) => r.bytes(),
            Thing::Bytes(b) => b.to_vec(),
            _ => bail!("nothing to be read"),
        })
    }
    fn keep(&self, b: Vec<u8>, w: u32, h: u32) -> Result<host::Thing> {
        let n = w as usize * h as usize * 4;
        if b.len() != n {
            bail!("{} bytes are no {w} x {h} pixels", b.len());
        }
        let im = RgbaImage::from_raw(w, h, b).ok_or_else(|| anyhow!("a picture of another size than it says"))?;
        Ok(host::Thing { id: self.hold(Thing::Picture(Arc::new(im))), about: json!({"w": w, "h": h}) })
    }
    fn let_go(&self, thing: u64) {
        let gone = self.things.lock().unwrap().remove(&thing);
        drop(gone);
    }
    fn scratch(&self, name: &str) -> PathBuf {
        self.names.file(name)
    }
    fn write(&self, file: &Path, bytes: &[u8]) -> Result<()> {
        Ok(std::fs::write(file, bytes)?)
    }
    fn remove(&self, file: &Path) {
        let _ = std::fs::remove_file(file);
    }
    fn files(&self, list: &str) -> Vec<Listed> {
        self.at.files(list)
    }
    fn find(&self, list: &str, name: &str) -> Option<PathBuf> {
        self.at.find(list, name)
    }
    fn folders(&self, list: &str) -> Vec<PathBuf> {
        self.at.folders(list)
    }
    fn beside(&self, folder: &Path) -> Vec<PathBuf> {
        self.at.beside(folder)
    }
    fn is_folder(&self, path: &Path) -> bool {
        self.at.is_folder(path)
    }
    fn size(&self, file: &Path) -> Option<u64> {
        self.at.size(file)
    }
    fn header(&self, file: &Path) -> Option<Arc<Header>> {
        self.at.header(file)
    }
    fn long(&self, file: &Path, key: &str) -> Option<Value> {
        self.at.long(file, key)
    }
    fn known(&self, file: &Path) -> Info {
        self.at.known(file)
    }
    fn read(&self, file: &Path, tensor: Option<&str>) -> Result<Vec<u8>> {
        self.at.read(file, tensor)
    }
    fn eyes(&self, file: &Path) -> bool {
        self.at.eyes(file)
    }
    fn tokenizer(&self, name: &str) -> PathBuf {
        self.at.tokenizer(name)
    }
}

/// The inputs one of the crate's nodes cannot do without, each a wire: (input, what the messages call it). None: not one of its nodes.
pub fn required(ty: &str) -> Option<&'static [(&'static str, &'static str)]> {
    nodes::NODES.iter().find(|n| n.0 == ty).map(|n| n.2)
}

pub fn title(ty: &str) -> Option<&'static str> {
    nodes::NODES.iter().find(|n| n.0 == ty).map(|n| n.1)
}

/// Runs one of the crate's nodes, on a thread of its own. A job that is let go of ends what it was waiting for, and with that the thread.
pub async fn run(ctx: &Ctx<'_>, ty: &str, ins: &Inputs<'_>) -> Result<Vec<Vec<Item>>> {
    let (tx, mut asks) = mpsc::unbounded_channel();
    let job = Arc::new(Job { at: Folders::of(&ctx.app.inst()), app: ctx.app.clone(), names: ctx.names.clone(), flag: ctx.flag.clone(), asks: tx, things: Default::default(), sent: Default::default() });
    let (mut said, mut wires) = (Map::new(), BTreeMap::new());
    for (k, v) in &ins.node.inputs {
        if ins.wired(k) {
            wires.insert(k.clone(), ins.list(k).iter().map(|it| job.wire(it)).collect::<Vec<_>>());
        } else {
            said.insert(k.clone(), v.clone());
        }
    }
    let (ty, used, preview) = (ty.to_owned(), ins.used.to_vec(), ctx.preview);
    let mut work = tokio::task::spawn_blocking(move || {
        let host: Arc<dyn Host> = job.clone();
        host::with(&host, || -> Result<Vec<Vec<Item>>> {
            let wires = wires.into_iter().map(|(k, l)| Ok((k, l.into_iter().map(nodes::Item::of).collect::<Result<_>>()?))).collect::<Result<_>>()?;
            let out = nodes::run(&host, &nodes::Inputs { ty, said, wires, used }, preview)?;
            out.iter().map(|l| l.iter().map(|it| job.item(it.wire()?)).collect()).collect()
        })
    });
    let mut going = FuturesUnordered::new();
    loop {
        tokio::select! {
            r = &mut work => return r?,
            Some(a) = asks.recv() => going.push(answer(ctx, a)),
            Some(()) = going.next(), if !going.is_empty() => {}
        }
    }
}

async fn answer(ctx: &Ctx<'_>, a: Ask) {
    // (who asked may be gone)
    match a {
        Ask::Engine(cmd, to) => drop(to.send(ctx.engine(cmd).await)),
        Ask::Work { what, on, how, to } => drop(to.send(works::waited_for(ctx, &what, &on, how).await)),
    }
}
