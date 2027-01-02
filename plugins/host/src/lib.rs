//! Korat's side of plugins (docs/plugins.md): [`read`] takes a plugin's file apart, [`Plugin::load`] makes it ready, [`Plugin::run`] calls it.
//!
//! A plugin's code runs in this process, on as many cores as there are, within one boundary: the data. It is WebAssembly, whose addresses are
//! numbers of 32 bits into a memory of its own; that memory lies in a stretch of address space with nothing else in it, longer than any address
//! it can make, so the processor itself keeps it in, at no cost. What it can call is a closed list
//! (`sandbox::CALLS`): some list and read files in a few folders ([`Place`]), some work on graphics memory of its own, two ask the network. A function has
//! data or the network, never both ([`Task::net`]): what one with data has made leaves by the outputs of its node, and by nothing else. Whatever it answers is taken for a stranger's word: every place and length goes through [`pure::span`].
//!
//! The arithmetic all this hangs on is in `pure`, small enough for the tests to go through every value it can get.

#![cfg_attr(not(feature = "run"), allow(dead_code))]

use std::collections::BTreeMap;
use std::sync::Arc;

use serde_json::{Map, Value as Json};
use sha2::{Digest, Sha256};

pub use pure::{address, base, public, beneath};
use pure::leb;

#[cfg(feature = "run")]
mod gpu;
pub mod pak;
mod pure;
pub mod sites;
pub mod source;
pub mod solid;
#[cfg(feature = "run")]
mod sandbox;

#[cfg(feature = "run")]
pub use sandbox::Plugin;

/// The version of the contract between Korat and a plugin's code.
pub const ABI: u32 = 1;
/// The section of the file that holds what the plugin says of itself.
const SECTION: &str = "korat.plugin";
/// The largest file taken for a plugin.
pub const LARGEST: usize = 256 << 20;

/// A plugin's file: what it says of itself, and its name everywhere (a hash of all of it).
pub struct Read {
    pub says: Json,
    pub id: String,
}

pub fn id_of(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

/// Reads what a plugin's file says of itself, without running any of it.
pub fn read(bytes: &[u8]) -> Result<Read, String> {
    let bad = || "not a WebAssembly module".to_owned();
    if bytes.len() > LARGEST {
        return Err(format!("larger than {} MB", LARGEST >> 20));
    }
    let mut at = bytes.strip_prefix(b"\0asm\x01\0\0\0").ok_or_else(bad)?;
    let mut says = None;
    while let Some((&kind, rest)) = at.split_first() {
        let (len, rest) = leb(rest).ok_or_else(bad)?;
        let (body, rest) = rest.split_at_checked(len).ok_or_else(bad)?;
        at = rest;
        if kind != 0 {
            continue;
        }
        let (n, body) = leb(body).ok_or_else(bad)?;
        let (name, body) = body.split_at_checked(n).ok_or_else(bad)?;
        if name == SECTION.as_bytes() && says.replace(body).is_some() {
            return Err("it describes itself twice".into());
        }
    }
    let says = says.ok_or("no plugin of Korat's: it does not say what its nodes are")?;
    let mut says: Json = serde_json::from_slice(says).map_err(|e| format!("plugin.json: {e}"))?;
    let id = id_of(bytes);
    // The original binaries keep their version and license. Match only their exact
    // bytes so that an update replaces the existing installation under its new ID.
    if let (Some(name), Some(version)) = (says["name"].as_str(), says["version"].as_str()) {
        if let Some(e) = source::executor(name).filter(|e| e.published_as(name, version, &id)) {
            says["name"] = e.id.as_str().into();
            says["title"] = e.title.as_str().into();
        }
    }
    Ok(Read { says, id })
}

// ---------------------------------------------------------------- values

/// A picture (four bytes a pixel) or a mask (one).
#[derive(Clone, Debug, PartialEq)]
pub struct Pixels {
    pub w: u32,
    pub h: u32,
    pub px: Arc<Vec<u8>>,
}

/// Samples of a sound, one of each channel in turn.
#[derive(Clone, Debug, PartialEq)]
pub struct Audio {
    pub rate: u32,
    pub channels: u32,
    pub samples: Vec<f32>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Image(Pixels),
    Mask(Pixels),
    Audio(Audio),
    /// Another file, by its ending: goes into a plugin, never out of one.
    File(String, Vec<u8>),
    Mesh(solid::Mesh),
    Rig(solid::Rig),
    Text(String),
    Number(f64),
    Bool(bool),
}

/// How many bytes a value the plugin gives has, by what it says it is (`None`: nonsense).
fn bytes_of(v: &Json) -> Option<u64> {
    let len = v["len"].as_u64()?;
    let two = |k: &str| Some((v[k][0].as_u64()?, v[k][1].as_u64()?));
    let right = if let Some((w, h)) = two("image") {
        pure::picture(w, h, 4) == Some(len)
    } else if let Some((w, h)) = two("mask") {
        pure::picture(w, h, 1) == Some(len)
    } else if let Some((rate, channels)) = two("audio") {
        (1..=768_000).contains(&rate) && (1..=64).contains(&channels) && len % (4 * channels) == 0
    } else {
        // (a file as it is could hold anything, something to be run among it: what a plugin gives is data of these kinds, and files are Korat's to write)
        false
    };
    right.then_some(len)
}

/// Where a plugin reads files, and nowhere else. A place's name has been through [`pure::inside`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Place<'a> {
    /// `own/<name>`: the plugin's own folder
    Own(&'a str),
    /// `inputs/<name>`: of the app's assets, what its user brought in
    Inputs(&'a str),
    /// `outputs/<name>`: ... and what was made
    Outputs(&'a str),
    /// `models/<list>/<name>`: the model folders
    Models(&'a str, &'a str),
    /// `picked/<option>`: what its user picked there, in the system's own file dialog
    Picked(&'a str),
}

impl Place<'_> {
    fn of(path: &str) -> Option<Place<'_>> {
        let (at, name) = path.split_once('/').filter(|(_, name)| pure::inside(name))?;
        match at {
            "own" => Some(Place::Own(name)),
            "inputs" => Some(Place::Inputs(name)),
            "outputs" => Some(Place::Outputs(name)),
            "models" => name.split_once('/').map(|(list, name)| Place::Models(list, name)),
            "picked" => Some(Place::Picked(name)),
            _ => None,
        }
    }
}

/// A folder whose files a plugin can list.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Folder<'a> {
    Own,
    Inputs,
    Outputs,
    /// `models/<list>`, or a folder in it (`models/llm/a`): who describes models looks around in one ([`beside`]), any other is given none
    Models(&'a str),
}

impl Folder<'_> {
    fn of(path: &str) -> Option<Folder<'_>> {
        match path.split_once('/') {
            None if path == "own" => Some(Folder::Own),
            None if path == "inputs" => Some(Folder::Inputs),
            None if path == "outputs" => Some(Folder::Outputs),
            Some(("models", list)) if pure::inside(list) => Some(Folder::Models(list)),
            _ => None,
        }
    }
}

/// A file in a list: its name in the folder (`a/b.png`), its bytes, when it was changed (seconds since 1970).
#[derive(Clone, Debug, PartialEq)]
pub struct Listed {
    pub name: String,
    pub size: u64,
    pub modified: f64,
}

/// The files in a folder and the folders in it, the newest first: what begins with a point is left out, and a link to another folder is not followed.
pub fn files_in(dir: &std::path::Path) -> Vec<Listed> {
    const MOST: usize = 50_000;
    fn walk(dir: &std::path::Path, above: &str, deep: usize, out: &mut Vec<Listed>) {
        for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let Some(own) = e.file_name().to_str().filter(|n| !n.starts_with('.')).map(str::to_owned) else { continue };
            let name = if above.is_empty() { own } else { format!("{above}/{own}") };
            if out.len() >= MOST || !pure::inside(&name) {
                continue;
            }
            if e.file_type().is_ok_and(|t| t.is_dir()) {
                if deep < 8 {
                    walk(&e.path(), &name, deep + 1, out);
                }
            } else if let Some(m) = std::fs::metadata(e.path()).ok().filter(|m| m.is_file()) {
                let modified = m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0.0, |d| d.as_secs_f64());
                out.push(Listed { name, size: m.len(), modified });
            }
        }
    }
    let mut out = Vec::new();
    walk(dir, "", 0, &mut out);
    out.sort_by(|a, b| b.modified.total_cmp(&a.modified).then_with(|| a.name.cmp(&b.name)));
    out
}

/// What lies in one folder and not in those below it, for a function that looks around among a model's files: files under the names models have ([`pak`]), folders with `/` behind theirs.
pub fn beside(dir: &std::path::Path) -> Vec<Listed> {
    let one = |p: std::path::PathBuf| {
        let name = p.file_name()?.to_str().filter(|n| !n.starts_with('.') && pure::inside(n))?.to_owned();
        if p.is_dir() {
            return Some(Listed { name: name + "/", size: 0, modified: 0.0 });
        }
        let (size, at) = pak::stamp(&p)?;
        Some(Listed { name, size, modified: at.and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0.0, |d| d.as_secs_f64()) })
    };
    pak::list(dir).into_iter().filter_map(one).collect()
}

/// Finds the file of a place, and the files of a folder: whoever runs a plugin knows where its folders are.
#[derive(Clone, Default)]
pub struct Finds {
    /// Whose folders these are: what a plugin made ready from one's is not laid before another's.
    pub whose: String,
    #[allow(clippy::type_complexity)]
    pub file: Option<Arc<dyn Fn(Place) -> Option<std::path::PathBuf> + Send + Sync>>,
    #[allow(clippy::type_complexity)]
    pub list: Option<Arc<dyn Fn(Folder) -> Option<Vec<Listed>> + Send + Sync>>,
}

impl std::fmt::Debug for Finds {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(if self.file.is_some() { "Finds" } else { "Finds nothing" })
    }
}

/// A request of a function that has the network: a `GET`, or a `POST` of a body of some kind.
#[derive(Clone, Copy)]
pub struct Ask<'a> {
    /// beneath one of `to`
    pub url: &'a str,
    pub body: Option<(&'static str, &'a [u8])>,
    /// Where it may be led on to.
    pub to: &'a [String],
    pub stop: &'a std::sync::atomic::AtomicBool,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Answer {
    pub status: u16,
    pub body: Vec<u8>,
}

/// The network, for a function that has it: the addresses its definition names, and who asks there.
#[derive(Clone, Default)]
pub struct Net {
    /// [`base`]s
    pub to: Vec<String>,
    pub ask: Option<Arc<dyn Fn(Ask) -> Result<Answer, String> + Send + Sync>>,
}

impl std::fmt::Debug for Net {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self.to)
    }
}

/// The engine beside a function on the backend (docs/kernels.md): the models it runs there, on the kernel library of the device module. What it may say is a list ([`sandbox::ENGINE`]); names of
/// models are its plugin's own, a file is one of a [`Place`], and what a plan does is looked through by the engine, launch by launch. The numbers that come back are the plugin's, as those of the
/// card are: they leave by its outputs.
#[derive(Clone, Default)]
pub struct Works {
    /// Sends a request with the numbers that go with it. They are done in the order in which they are sent.
    #[allow(clippy::type_complexity)]
    pub send: Option<Arc<dyn Fn(Json, Vec<u8>) -> Result<Waiting, String> + Send + Sync>>,
    /// Hears a sound while it is made (not set: nobody listens): the number of the call, the output's name, which value of a channel this begins with, and the values. The same goes out by the
    /// output when the function has ended; whoever listens has it earlier.
    #[allow(clippy::type_complexity)]
    pub hears: Option<Arc<dyn Fn(usize, &str, u64, Audio) + Send + Sync>>,
}
/// Waits for what the engine answers, and the numbers that come with it. Dropped, nobody wants it any more.
pub type Waiting = Box<dyn FnOnce() -> Result<(Json, Vec<u8>), String> + Send>;

impl std::fmt::Debug for Works {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(if self.send.is_some() { "Works" } else { "Works nowhere" })
    }
}

/// One call of a node: its options, and what came into its inputs.
#[derive(Clone, Debug, Default)]
pub struct Call {
    pub options: Map<String, Json>,
    pub inputs: BTreeMap<String, Vec<Value>>,
}

/// What a node is to do.
#[derive(Clone, Debug, Default)]
pub struct Task {
    /// the function's name in the plugin
    pub node: String,
    /// The node goes over a picture in bands, each with so many rows more at its edges: what a pixel becomes needs no row further away.
    pub bands: Option<u32>,
    pub finds: Finds,
    /// A function that has the network (`net.ask`) sees no data: nothing came into its node, it opens no file and works on no card. What it knows are
    /// the options, which its user typed on that node. [`Plugin::run`] runs none that has both.
    pub net: Net,
    pub works: Works,
    pub calls: Vec<Call>,
}

/// What a call gave, by its outputs.
pub type Given = BTreeMap<String, Vec<Value>>;

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_folder_is_listed_with_what_can_be_opened_again() {
        let dir = std::env::temp_dir().join(format!("korat-plugin-list-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("mcp/.hidden")).unwrap();
        for (k, f) in ["a.png", "mcp/2.png", ".secret", "mcp/.hidden/x.png"].iter().enumerate() {
            std::fs::write(dir.join(f), vec![0; k + 1]).unwrap();
        }
        // (a way out of it, and one round and round)
        #[cfg(unix)]
        std::os::unix::fs::symlink("/", dir.join("root")).unwrap();
        let mut all = files_in(&dir);
        assert!(all.windows(2).all(|x| x[0].modified >= x[1].modified) && all.iter().all(|x| x.modified > 1.6e9));
        all.sort_by(|a, b| a.name.cmp(&b.name));
        assert_eq!(all.iter().map(|x| (x.name.as_str(), x.size)).collect::<Vec<_>>(), [("a.png", 1), ("mcp/2.png", 2)]);
        assert!(all.iter().all(|x| pure::inside(&x.name)) && files_in(&dir.join("none")).is_empty());
        let _ = std::fs::remove_dir_all(&dir);
        for (path, is) in [("own", Some(Folder::Own)), ("inputs", Some(Folder::Inputs)), ("outputs", Some(Folder::Outputs)), ("models/loras", Some(Folder::Models("loras"))), ("", None), ("/", None), ("inputs/", None), ("models", None), ("models/", None), ("models/..", None), ("models/a/b", Some(Folder::Models("a/b"))), ("models/a/../b", None), ("picked", None), ("home", None)] {
            assert_eq!(Folder::of(path), is, "{path}");
        }
    }

    fn module(sections: &[(&str, &[u8])]) -> Vec<u8> {
        let mut m = b"\0asm\x01\0\0\0".to_vec();
        for (name, body) in sections {
            m.extend([0, (1 + name.len() + body.len()) as u8, name.len() as u8]);
            m.extend(name.as_bytes());
            m.extend(*body);
        }
        m
    }

    #[test]
    fn a_plugin_says_what_it_is_without_being_run() {
        let r = read(&module(&[("name", b"x"), (SECTION, br#"{"name": "a"}"#)])).unwrap();
        assert_eq!((r.says["name"].as_str(), r.id.len()), (Some("a"), 64));
        for (bad, why) in [
            (b"MZ".to_vec(), "not a WebAssembly"),
            (module(&[]), "does not say"),
            (module(&[(SECTION, b"{}"), (SECTION, b"{}")]), "twice"),
            (module(&[(SECTION, b"{")]), "plugin.json"),
            (b"\0asm\x01\0\0\0\0\x7fabc".to_vec(), "not a WebAssembly"),
            (b"\0asm\x01\0\0\0\0\xff\xff\xff\xff\xff\x01".to_vec(), "not a WebAssembly"),
        ] {
            let e = read(&bad).err().unwrap();
            assert!(e.contains(why), "{e}");
        }
    }

    #[test]
    fn a_value_has_the_bytes_it_says() {
        assert_eq!(bytes_of(&json!({"image": [4, 2], "len": 32})), Some(32));
        for (path, is) in [("own/a/b", Some(Place::Own("a/b"))), ("models/loras/x/y.safetensors", Some(Place::Models("loras", "x/y.safetensors"))), ("picked/weights", Some(Place::Picked("weights"))), ("inputs/a.png", Some(Place::Inputs("a.png"))), ("outputs/mcp/3.png", Some(Place::Outputs("mcp/3.png")))] {
            assert_eq!(Place::of(path), is);
        }
        for bad in ["own", "own/", "own/../x", "/etc/passwd", "etc/passwd", "models/x", "models/../x", "models//x", "home/x", "own//x", "own/C:/x", ""] {
            assert_eq!(Place::of(bad), None, "{bad}");
        }
        for bad in [json!({"image": [4, 2], "len": 31}), json!({"image": [0, 2], "len": 0}), json!({"mask": [1u64 << 40, 1], "len": 1u64 << 40}), json!({"audio": [48000, 2], "len": 12}), json!({"audio": [0, 0], "len": 0}), json!({"file": "mp4", "len": 9}), json!({"len": 5}), json!("text")] {
            assert_eq!(bytes_of(&bad), None, "{bad}");
        }
    }
}
