//! A tool as a workflow registers it: what it is, what it takes, where what it makes goes.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// The parameter that names one.
pub const OUTPUT_DIR: &str = "output_dir";
/// The parameter that names the workspace, there when the conversation has more than one.
pub const WORKSPACE: &str = "workspace";

/// A parameter as its workflow has it.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct ToolParam {
    pub name: String,
    /// What it takes: the type of the wire it goes out on (`image`, `text`, `number` …).
    pub kind: String,
    /// Whether that is a file.
    pub file: bool,
    /// Its JSON schema, but its description, which the conversation's tool-description file words.
    pub schema: Value,
    pub required: bool,
    /// The node it goes into, the prompt key of that node's input, and that input's name.
    pub node: String,
    pub key: String,
    pub input: String,
}

/// What a tool is, as its workflow has it.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct ToolSpec {
    /// Its tool ID: letters, digits, `_` and `-`.
    pub id: String,
    pub about: String,
    pub params: Vec<ToolParam>,
}

impl ToolSpec {
    /// Whether a call made for `self` is one `now` takes: the same tool ID, and parameters of the same names and types.
    /// What it says of itself, its defaults and its ranges may differ.
    pub fn same_call(&self, now: &ToolSpec) -> bool {
        self.id == now.id
            && self.params.len() == now.params.len()
            && self.params.iter().all(|p| now.params.iter().any(|q| p.name == q.name && p.kind == q.kind && p.schema["type"] == q.schema["type"]))
    }

    /// Whether a tool taken out as `self` can come back where `now` is: it is still that tool, and says the same of itself.
    pub fn still(&self, now: &ToolSpec) -> bool {
        self.same_call(now) && self.about == now.about
    }
}

/// A file a call names.
#[derive(Clone, Debug, PartialEq)]
pub enum Given {
    /// One on this computer.
    Here(PathBuf),
    Bytes(Vec<u8>),
}

/// Puts a file into `dir` as `<n>.<extension>` (names as short as they can be: a model reads them), `n` one past the
/// highest there; never over another file (two at once each get their own number). `fill` writes it at the path it is
/// given.
pub fn place_numbered(dir: &Path, extension: &str, fill: impl FnOnce(&Path) -> std::io::Result<()>) -> std::io::Result<PathBuf> {
    static PART: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    std::fs::create_dir_all(dir)?;
    // (written under a name of its own first, then given its number in one step)
    let part = dir.join(format!(".korat-{}-{}.part", std::process::id(), PART.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
    let _ = std::fs::remove_file(&part);
    if let Err(error) = fill(&part) {
        let _ = std::fs::remove_file(&part);
        return Err(error);
    }
    let mut n = highest_number(dir) + 1;
    let placed = loop {
        let to = dir.join(format!("{n}.{extension}"));
        match std::fs::hard_link(&part, &to) {
            Ok(()) => break Ok(to),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists || to.exists() => n += 1,
            // (a disk without hard links)
            Err(_) => break std::fs::rename(&part, &to).map(|()| to),
        }
    };
    let _ = std::fs::remove_file(&part);
    placed
}

/// The highest `<n>` of the files named `<n>.<extension>` in a folder (0: none).
fn highest_number(dir: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(dir) else { return 0 };
    entries.flatten().filter_map(|e| e.file_name().to_str().and_then(|n| n.split_once('.')).and_then(|(stem, _)| stem.parse::<u64>().ok())).max().unwrap_or(0)
}
