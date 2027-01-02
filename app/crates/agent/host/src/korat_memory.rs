//! Two-tier, plain-Markdown memory.
//!
//! A memory is one Markdown file: named by the memory's name, with its
//! one-sentence description in the front matter and its content below.
//!
//! ```text
//! ~/.korat/agent/memory/<name>.md        global
//! <workspace>/.korat/memory/<name>.md    that project's
//! ```
//!
//! The files are all there is. The conversation context carries the name and
//! the description of every memory of each enabled tier, read from the files
//! for every run; the model fetches a content by name through the read tool,
//! which leaves the description out: the model has it already. The `KORAT.md`
//! beside each `memory/` is not memory: it is a standing instruction file,
//! read for every run whether memory is on or not, and only by the instruction
//! loader ([`crate::project_memory`]), so it reaches the model exactly once.

use crate::{
    memory_archive_file::{read_bounded_nofollow, read_head_nofollow, write_all_nofollow},
    model::JsonObject,
    prompt_profile::{PromptKey, PromptProfile},
    remote_memory::{WriteError, ABSENT},
};
use serde::Serialize;
use std::{
    fs,
    fs::{File, OpenOptions},
    path::{Path, PathBuf},
};

/// Directory holding a tier's memories.
pub const MEMORY_DIR: &str = "memory";
/// Root directory of the global tier, under the home directory.
pub const USER_DIR: &str = crate::capabilities::USER_DIRECTORY;
/// Root directory of a workspace's tier, under the workspace.
pub const WORKSPACE_DIR: &str = crate::capabilities::WORKSPACE_DIRECTORY;

/// Largest content of one memory, in bytes. Generous for prose, small enough
/// that a runaway write cannot exhaust the context or the disk.
pub const MAX_DOCUMENT_BYTES: usize = 256 * 1024;
/// How much of a file is read for its front matter, which holds the
/// description, when only that is wanted.
pub(crate) const HEAD_BYTES: usize = 4 * 1024;
/// Largest file: a content and the front matter above it.
const MAX_FILE_BYTES: usize = MAX_DOCUMENT_BYTES + HEAD_BYTES;
/// The most the names and descriptions of one tier may take of the context.
const MAX_LIST_BYTES: usize = 64 * 1024;
/// Longest accepted name, including the `.md` of its file.
const MAX_NAME_CHARS: usize = 120;
/// Longest accepted description.
const MAX_DESCRIPTION_CHARS: usize = 300;

/// Which tier a memory operation addresses.
///
/// The two tiers are independent directories with identical structure. Neither
/// shadows the other: both are loaded, and a document name may exist in both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryTier {
    /// `~/.korat/agent` — shared by every workspace on this machine.
    Global,
    /// `<workspace>/.korat` — scoped to the open workspace.
    Project,
}

impl MemoryTier {
    pub fn prompt_key(self) -> PromptKey {
        match self {
            Self::Global => PromptKey::MemoryTierGlobal,
            Self::Project => PromptKey::MemoryTierProject,
        }
    }

    /// Human-facing tier label used in errors.
    pub fn label(self) -> &'static str {
        match self {
            Self::Global => "global memory",
            Self::Project => "project memory",
        }
    }
}

/// A resolved, existing-or-creatable memory tier root.
///
/// Holding one of these means the host — not the model — chose the directory.
/// Tools name documents; they never supply paths.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryRoot {
    tier: MemoryTier,
    place: MemoryPlace,
}

/// Where a tier's own directory is.
#[derive(Clone, Debug, PartialEq, Eq)]
enum MemoryPlace {
    /// On this computer: `~/.korat/agent`, or a local workspace's.
    Local(PathBuf),
    /// In the folder of a workspace on another machine, reached through that
    /// machine's shell ([`crate::remote_memory`]).
    Remote(crate::remote_memory::RemoteMemoryPlace),
}

impl MemoryRoot {
    pub fn tier(&self) -> MemoryTier {
        self.tier
    }

    /// The tier's own directory: on this computer, or for a tier on
    /// another machine its path there.
    fn root(&self) -> PathBuf {
        match &self.place {
            MemoryPlace::Local(root) => root.clone(),
            MemoryPlace::Remote(place) => Path::new(&place.root).join(WORKSPACE_DIR),
        }
    }

    fn remote(&self) -> Option<&crate::remote_memory::RemoteMemoryPlace> {
        match &self.place {
            MemoryPlace::Local(_) => None,
            MemoryPlace::Remote(place) => Some(place),
        }
    }

    /// `<root>/memory`
    pub fn memory_dir(&self) -> PathBuf {
        self.root().join(MEMORY_DIR)
    }

    /// The file of an already-validated name: `<root>/memory/<name>.md`.
    fn document_path(&self, name: &str) -> PathBuf {
        self.memory_dir().join(file_name(name))
    }
}

/// Resolves the global tier at `~/.korat/agent`.
///
/// Returns `None` when the platform reports no home directory, which makes
/// global memory unavailable rather than falling back to another location.
pub fn global_root(home: Option<&Path>) -> Option<MemoryRoot> {
    home.map(|home| MemoryRoot {
        tier: MemoryTier::Global,
        place: MemoryPlace::Local(home.join(USER_DIR)),
    })
}

/// Resolves the project tier at `<workspace>/.korat`.
///
/// Returns `None` for a workspace with no stable directory (a temporary or
/// unsupported workspace), so project memory fails closed instead of leaking
/// into the global tier.
pub fn project_root(workspace: Option<&Path>) -> Option<MemoryRoot> {
    workspace.map(|workspace| MemoryRoot {
        tier: MemoryTier::Project,
        place: MemoryPlace::Local(workspace.join(WORKSPACE_DIR)),
    })
}

/// The project tier of a workspace on another machine: `.korat` in that
/// workspace's folder there, shared by every conversation of the workspace
/// and still there after any of them is deleted.
pub(crate) fn remote_project_root(place: crate::remote_memory::RemoteMemoryPlace) -> MemoryRoot {
    MemoryRoot {
        tier: MemoryTier::Project,
        place: MemoryPlace::Remote(place),
    }
}

/// Normalizes a memory's name, which its file is named by.
///
/// The model may write `notes`, `notes.md` or `notes.MD`; all resolve to
/// `notes`. Anything that could escape the memory directory — a path
/// separator, a drive letter, `..`, a NUL, a leading dot — is rejected rather
/// than sanitized, so a rejected name never silently becomes a different one.
pub fn normalize_document_name(raw: &str) -> Result<String, String> {
    let mut name = normalize_named_document(raw, "Memory")?;
    name.truncate(name.len() - DOCUMENT_SUFFIX.len());
    Ok(name)
}

const DOCUMENT_SUFFIX: &str = ".md";

fn file_name(name: &str) -> String {
    format!("{name}{DOCUMENT_SUFFIX}")
}

/// The memory a file in a tier's directory is, or `None` for a file whose name
/// no memory can have.
fn name_of_file(file: &str) -> Option<String> {
    let name = file.strip_suffix(DOCUMENT_SUFFIX)?;
    normalize_document_name(name).ok().filter(|normalized| normalized == name)
}

/// The rules of [`normalize_document_name`] for any directory of named Markdown
/// documents, with `noun` naming the kind of document in every error.
pub(crate) fn normalize_named_document(raw: &str, noun: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(format!("{noun} name must not be empty"));
    }
    if trimmed.chars().count() > MAX_NAME_CHARS {
        return Err(format!(
            "{noun} name must not exceed {MAX_NAME_CHARS} characters"
        ));
    }

    // Strip an optional, case-insensitive `.md` suffix before validating the
    // stem, so `.md` itself (an empty stem) is rejected like any other empty
    // name instead of becoming a dotfile.
    let stem = match trimmed.len().checked_sub(3) {
        Some(cut) if trimmed[cut..].eq_ignore_ascii_case(".md") => &trimmed[..cut],
        _ => trimmed,
    };
    if stem.is_empty() {
        return Err(format!("{noun} name must not be empty"));
    }

    if stem.contains('/') || stem.contains('\\') {
        return Err(format!(
            "{noun} name must be a single file name, without path separators"
        ));
    }
    if stem.contains(':') {
        return Err(format!("{noun} name must not contain a drive or data-stream separator"));
    }
    if stem.contains('\0') {
        return Err(format!("{noun} name must not contain a NUL character"));
    }
    if stem.starts_with('.') {
        return Err(format!("{noun} name must not start with a dot"));
    }
    if stem.chars().any(|character| character.is_control()) {
        return Err(format!("{noun} name must not contain control characters"));
    }
    // `.` and `..` are already excluded by the leading-dot rule; this covers
    // trailing-dot and trailing-space names, which Windows silently truncates
    // and would therefore resolve to a different file than the one named.
    if stem.ends_with('.') || stem.ends_with(' ') {
        return Err(format!("{noun} name must not end with a dot or space"));
    }
    if stem
        .chars()
        .any(|character| matches!(character, '<' | '>' | '"' | '|' | '?' | '*'))
    {
        return Err(format!(
            "{noun} name must not contain reserved characters: < > \" | ? *"
        ));
    }
    // Windows reserved device names (CON, NUL, COM1, and others) resolve as
    // devices rather than files. Reject their case-insensitive stem before any
    // dot suffix.
    let device_stem = stem.split('.').next().unwrap_or(stem);
    let is_reserved_device = matches!(
        device_stem.to_ascii_uppercase().as_str(),
        "CON" | "PRN" | "AUX" | "NUL"
    ) || {
        let upper = device_stem.to_ascii_uppercase();
        (upper.starts_with("COM") || upper.starts_with("LPT"))
            && upper.len() == 4
            && upper.as_bytes()[3].is_ascii_digit()
            && upper.as_bytes()[3] != b'0'
    };
    if is_reserved_device {
        return Err(format!("{noun} name must not use a Windows reserved device name (CON, NUL, COM1, and similar names)"));
    }

    Ok(format!("{stem}.md"))
}

/// Validates the description supplied with a write, and puts it on one line.
fn normalize_description(raw: &str) -> Result<String, String> {
    let collapsed = one_line(raw);
    if collapsed.is_empty() {
        return Err("Memory description must not be empty; describe what this memory records in one sentence".into());
    }
    if collapsed.chars().count() > MAX_DESCRIPTION_CHARS {
        return Err(format!(
            "Memory description must not exceed {MAX_DESCRIPTION_CHARS} characters; put the full text in the content"
        ));
    }
    Ok(collapsed)
}

fn one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// A memory's file taken apart: what its front matter says, and the content
/// below it.
struct Parts<'a> {
    /// The front matter's lines, for the keys that are not the host's.
    front: Vec<&'a str>,
    description: String,
    content: &'a str,
}

/// Reads a file the way [`composed`] writes it. One put there by hand may have
/// no front matter, or none that names a description: all of it is the content
/// then, or the description is empty.
fn parts_of(text: &str) -> Parts<'_> {
    let text = crate::config_file::text_without_bom(text);
    let lines = text.lines().collect::<Vec<_>>();
    let (_, description, below) = crate::capabilities::skill_frontmatter_as_written(&lines);
    if below == 0 {
        return Parts { front: Vec::new(), description: String::new(), content: text };
    }
    let mut content = text;
    for _ in 0..below {
        content = content.split_once('\n').map_or("", |(_, rest)| rest);
    }
    // The blank line between the two is neither's.
    let content = content.strip_prefix("\r\n").or_else(|| content.strip_prefix('\n')).unwrap_or(content);
    Parts { front: lines[1..below - 1].to_vec(), description: one_line(&description), content }
}

/// The file of a memory. `front` is the front matter it had, whose other keys
/// stay as they are.
fn composed(front: &[&str], description: &str, content: &str) -> String {
    let mut front = front.iter().map(|line| (*line).to_owned()).collect::<Vec<_>>();
    crate::capability_edit::set_frontmatter_key(&mut front, "description", description);
    format!("---\n{}\n---\n\n{content}", front.join("\n"))
}

/// One memory as the conversation context and the window list it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ListedMemory {
    pub name: String,
    /// Empty for a file whose front matter has none.
    pub description: String,
}

/// Every memory of a tier, by name: the files as they are now, on this
/// computer or on the workspace's.
pub fn list_documents(root: &MemoryRoot) -> Result<Vec<ListedMemory>, String> {
    let heads = match &root.place {
        MemoryPlace::Local(_) => local_heads(&root.memory_dir())?,
        MemoryPlace::Remote(place) => crate::remote_memory::heads(place, HEAD_BYTES)?
            .ok_or_else(|| occupied_by_other(&shown_path(root, &root.memory_dir())))?,
    };
    let mut listed = heads
        .into_iter()
        .filter_map(|(file, head)| {
            Some(ListedMemory {
                name: name_of_file(&file)?,
                description: parts_of(&String::from_utf8_lossy(&head)).description,
            })
        })
        .collect::<Vec<_>>();
    listed.sort_by_cached_key(|memory| (memory.name.to_lowercase(), memory.name.clone()));
    Ok(listed)
}

/// The beginning of each file in a memory directory of this computer.
fn local_heads(directory: &Path) -> Result<Vec<(String, Vec<u8>)>, String> {
    match fs::symlink_metadata(directory) {
        Err(_) => return Ok(Vec::new()),
        Ok(metadata) if !metadata.is_dir() => return Err(occupied_by_other(&directory.to_string_lossy())),
        Ok(_) => {}
    }
    let entries = fs::read_dir(directory).map_err(|error| {
        let directory = directory.display();
        crate::ui_text::ui_text!("无法读取 {directory}：{error}", "Could not read {directory}: {error}")
    })?;
    Ok(entries
        .flatten()
        .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_file()))
        .filter_map(|entry| {
            let file = entry.file_name().into_string().ok()?;
            name_of_file(&file)?;
            Some((file, read_head_nofollow(&entry.path(), HEAD_BYTES).unwrap_or_default()))
        })
        .collect())
}

fn ensure_memory_dir(root: &MemoryRoot) -> Result<(), String> {
    let directory = root.memory_dir();
    // `create_dir_all` succeeds on an existing directory. A pre-existing
    // non-directory (or a link pointing at one) is rejected here, and the
    // no-follow write below rejects a linked document even if this passes.
    if let Ok(metadata) = fs::symlink_metadata(&directory) {
        if !metadata.is_dir() {
            return Err("Memory directory is occupied by a file or link with the same name".into());
        }
    }
    fs::create_dir_all(&directory).map_err(|_| "Could not create the memory directory".to_owned())
}

/// Filename of the mutation lock earlier builds kept inside each tier's
/// `memory/` directory, removed when it is found.
const LEGACY_MUTATION_LOCK_NAME: &str = ".memory.lock";

/// Takes the tier's cross-process mutation lock for one read→rewrite section.
///
/// Two Korat instances (for example production and browser-dev) share the
/// same user-level `~/.korat/agent` tree, and every mutation here reads a file
/// before it writes one. The in-process storage lock cannot see the other
/// process. The lock is blocking — mutations are tiny, so waiting beats
/// failing — and releases when the returned handle drops.
///
/// The lock file lives in the user's cache directory, named after the tier's
/// canonical directory, never inside the tier: project memory sits in the
/// user's repository, where a lock file is an untracked change that `git
/// status` keeps reporting.
fn acquire_mutation_lock(root: &MemoryRoot) -> Result<File, String> {
    use sha2::{Digest, Sha256};

    ensure_memory_dir(root)?;
    let directory = fs::canonicalize(root.memory_dir())
        .map_err(|_| "Could not resolve the memory directory".to_owned())?;
    let locks = dirs::cache_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("korat")
        .join("memory-locks");
    fs::create_dir_all(&locks)
        .map_err(|_| "Could not create the memory mutation lock directory".to_owned())?;
    let digest = Sha256::digest(directory.to_string_lossy().as_bytes());
    let lock_path = locks.join(format!("{}.lock", hex_prefix(&digest)));
    match fs::symlink_metadata(&lock_path) {
        Ok(metadata) if metadata.file_type().is_symlink() || !metadata.is_file() => {
            return Err("Memory mutation lock path is not a regular file".into());
        }
        _ => {}
    }
    let mut options = OpenOptions::new();
    options.read(true).write(true).create(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        use windows_sys::Win32::Storage::FileSystem::{
            FILE_FLAG_OPEN_REPARSE_POINT, FILE_SHARE_READ, FILE_SHARE_WRITE,
        };
        options
            .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
    }
    let file = options
        .open(&lock_path)
        .map_err(|_| "Could not open the memory mutation lock file".to_owned())?;
    let metadata = file
        .metadata()
        .map_err(|_| "Could not validate the memory mutation lock file".to_owned())?;
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        return Err("Memory mutation lock path is not a regular file".into());
    }
    fs2::FileExt::lock_exclusive(&file)
        .map_err(|_| "Could not acquire the memory mutation lock".to_owned())?;
    // Under the new lock, so no writer of this build is mid-mutation; a
    // regular file only, so a link of that name is left for the user to see.
    let legacy = root.memory_dir().join(LEGACY_MUTATION_LOCK_NAME);
    if fs::symlink_metadata(&legacy).is_ok_and(|metadata| metadata.is_file()) {
        let _ = fs::remove_file(legacy);
    }
    Ok(file)
}

/// The first 16 bytes of a digest as lowercase hex: plenty to keep the lock
/// files of different directories apart, short enough for any filesystem.
fn hex_prefix(digest: &[u8]) -> String {
    digest
        .iter()
        .take(16)
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

// ---------------------------------------------------------------------------
// The files, here and on another machine
// ---------------------------------------------------------------------------
//
// The three things every operation below is made of. A write and a removal name
// the file they were decided on, by its fingerprint, and are refused once it is
// another: a person's editor and another machine's Korat take no lock.

const OCCUPIED: &str = "Memory directory is occupied by a file or link with the same name";

/// Runs `work` as the tier's only writer: in this process, and for a tier on
/// this computer among every Korat on it.
fn as_only_writer<T>(root: &MemoryRoot, work: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    match &root.place {
        MemoryPlace::Local(_) => {
            let _lock = acquire_mutation_lock(root)?;
            work()
        }
        MemoryPlace::Remote(place) => {
            let lock = crate::remote_memory::mutation_lock(place);
            let _guard = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            work()
        }
    }
}

/// A file's fingerprint and bytes, `None` when there is no such memory — a link
/// in its place included.
fn read_file(root: &MemoryRoot, name: &str) -> Result<Option<(String, Vec<u8>)>, String> {
    if let MemoryPlace::Remote(place) = &root.place {
        return crate::remote_memory::read(place, &file_name(name), MAX_FILE_BYTES);
    }
    let path = root.document_path(name);
    match fs::symlink_metadata(&path) {
        Ok(metadata) if !metadata.is_file() => return Ok(None),
        Ok(metadata) if metadata.len() > MAX_FILE_BYTES as u64 => {
            return Err(format!("the file is larger than {MAX_FILE_BYTES} bytes"))
        }
        Ok(_) => {}
        Err(_) => return Ok(None),
    }
    let bytes = read_bounded_nofollow(&path, MAX_FILE_BYTES).map_err(|_| "the file cannot be read".to_owned())?;
    Ok(Some((local_fingerprint(&bytes), bytes)))
}

/// Puts `text` in a memory's file if that is still the one `expected` names:
/// its fingerprint, or [`ABSENT`].
fn write_file(root: &MemoryRoot, name: &str, expected: &str, text: &str) -> Result<(), WriteError> {
    if let MemoryPlace::Remote(place) = &root.place {
        return crate::remote_memory::write(place, &file_name(name), expected, text.as_bytes()).map(|_| ());
    }
    let path = root.document_path(name);
    match fs::symlink_metadata(&path) {
        Ok(_) if expected == ABSENT => return Err(WriteError::Changed),
        Ok(metadata) if !metadata.is_file() => return Err(WriteError::Occupied),
        Ok(_) => is_still(root, name, expected)?,
        Err(_) if expected == ABSENT => ensure_memory_dir(root).map_err(WriteError::Failed)?,
        Err(_) => return Err(WriteError::Changed),
    }
    write_all_nofollow(&path, text.as_bytes(), MAX_FILE_BYTES)
        .map_err(|_| WriteError::Failed("the file cannot be written".to_owned()))
}

/// Removes a memory's file if it is still the one `fingerprint` names. One that
/// is gone already is no error.
fn remove_file(root: &MemoryRoot, name: &str, fingerprint: &str) -> Result<(), WriteError> {
    if let MemoryPlace::Remote(place) = &root.place {
        return crate::remote_memory::remove(place, &file_name(name), fingerprint);
    }
    let path = root.document_path(name);
    match fs::symlink_metadata(&path) {
        Err(_) => return Ok(()),
        Ok(metadata) if !metadata.is_file() => return Err(WriteError::Occupied),
        Ok(_) => is_still(root, name, fingerprint)?,
    }
    fs::remove_file(&path).map_err(|error| WriteError::Failed(error.to_string()))
}

fn is_still(root: &MemoryRoot, name: &str, fingerprint: &str) -> Result<(), WriteError> {
    match read_file(root, name).map_err(WriteError::Failed)? {
        Some((found, _)) if found == fingerprint => Ok(()),
        _ => Err(WriteError::Changed),
    }
}

// ---------------------------------------------------------------------------
// What the model's tools do
// ---------------------------------------------------------------------------

/// A memory as the model's tools have it: its name and its content.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryDocument {
    pub name: String,
    pub content: String,
}

/// Reads one memory by name: its content alone. Its description is in the
/// context, and what the model has it does not read again.
pub fn read_document(root: &MemoryRoot, raw_name: &str) -> Result<MemoryDocument, String> {
    let name = normalize_document_name(raw_name)?;
    let (_, text) = text_for_tool(root, &name)?;
    let content = parts_of(&text).content.to_owned();
    Ok(MemoryDocument { name, content })
}

fn text_for_tool(root: &MemoryRoot, name: &str) -> Result<(String, String), String> {
    let (fingerprint, bytes) = read_file(root, name)
        .map_err(|error| format!("Could not read memory {name}: {error}"))?
        .ok_or_else(|| no_such_document(root, name))?;
    let text = String::from_utf8(bytes).map_err(|_| format!("Memory {name} is not valid UTF-8 text"))?;
    Ok((fingerprint, text))
}

/// The error for a memory the tier does not have, naming the ones it has, so a
/// guessed name is answered with the names to choose from.
fn no_such_document(root: &MemoryRoot, name: &str) -> String {
    let tier = root.tier().label();
    let names = list_documents(root)
        .unwrap_or_default()
        .into_iter()
        .map(|memory| memory.name)
        .collect::<Vec<_>>();
    if names.is_empty() {
        format!("No memory named {name} exists in {tier}, which is empty")
    } else {
        format!("No memory named {name} exists in {tier}; there are: {}", names.join(", "))
    }
}

/// Creates a new memory.
///
/// Refuses to overwrite an existing one: creation and modification stay
/// distinct so an accidental re-create cannot silently discard prior content.
pub fn create_document(
    root: &MemoryRoot,
    raw_name: &str,
    content: &str,
    raw_description: &str,
) -> Result<MemoryDocument, String> {
    let name = normalize_document_name(raw_name)?;
    let description = normalize_description(raw_description)?;
    validate_content(content)?;
    as_only_writer(root, || {
        write_file(root, &name, ABSENT, &composed(&[], &description, content)).map_err(|error| match error {
            WriteError::Changed => format!(
                "{name} already exists in {}; use the edit-memory tool or choose another name",
                root.tier().label()
            ),
            WriteError::Occupied => OCCUPIED.to_owned(),
            WriteError::Failed(error) => format!("Could not write memory {name}: {error}"),
        })
    })?;
    Ok(MemoryDocument { name, content: content.to_owned() })
}

/// Replaces one exact substring in an existing memory's content, and its
/// description.
///
/// The match must be unique, mirroring the file-editing tools: a non-unique
/// `old_text` is an ambiguous edit, not a request to change the first hit.
pub fn edit_document(
    root: &MemoryRoot,
    raw_name: &str,
    old_text: &str,
    new_text: &str,
    raw_description: &str,
) -> Result<MemoryDocument, String> {
    let name = normalize_document_name(raw_name)?;
    let description = normalize_description(raw_description)?;
    if old_text.is_empty() {
        return Err(
            "Text to replace must not be empty; use the create-memory tool for a new memory".into(),
        );
    }
    if old_text == new_text {
        return Err(
            "The old and replacement text are identical; there is no change to write".into(),
        );
    }
    let content = as_only_writer(root, || {
        let (fingerprint, text) = text_for_tool(root, &name)?;
        let existing = parts_of(&text);
        let content = replace_once(&name, existing.content, old_text, new_text)?;
        write_file(root, &name, &fingerprint, &composed(&existing.front, &description, &content)).map_err(|error| match error {
            WriteError::Changed => format!("Memory {name} changed while it was being edited; read it again and retry the edit"),
            WriteError::Occupied => OCCUPIED.to_owned(),
            WriteError::Failed(error) => format!("Could not write memory {name}: {error}"),
        })?;
        Ok(content)
    })?;
    Ok(MemoryDocument { name, content })
}

/// `content` with its one occurrence of `old_text` replaced.
fn replace_once(name: &str, content: &str, old_text: &str, new_text: &str) -> Result<String, String> {
    let occurrences = content.matches(old_text).count();
    if occurrences == 0 {
        return Err(format!("Could not find the text to replace in memory {name}"));
    }
    if occurrences > 1 {
        return Err(format!(
            "The text to replace occurs {occurrences} times in memory {name}; provide a longer unique match"
        ));
    }
    let content = content.replacen(old_text, new_text, 1);
    validate_content(&content)?;
    Ok(content)
}

// ---------------------------------------------------------------------------
// The user's own hands on the documents
// ---------------------------------------------------------------------------
//
// What the settings page's memory windows do. The model's tools above edit by
// exact replacement and never delete; a person reads the whole text, saves the
// whole text, and throws a document away. Errors here are read by that person,
// so they are in the interface's language.

/// A tier's memories and the folder they are in.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MemoryListing {
    pub folder: String,
    pub documents: Vec<ListedMemory>,
}

/// One memory opened to be read or changed.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct OpenedMemory {
    pub name: String,
    pub description: String,
    pub content: String,
    pub path: String,
    /// The file as it was read: a save or a delete is refused once it is
    /// another.
    pub fingerprint: String,
}

fn changed_elsewhere(name: &str) -> String {
    crate::ui_text::ui_text!(
        "{name} 在别处改过了，重新打开它再改",
        "{name} was changed elsewhere; open it again before changing it"
    )
}

fn gone(name: &str) -> String {
    crate::ui_text::ui_text!("{name} 已经不在了", "{name} is no longer there")
}

fn occupied_by_other(path: &str) -> String {
    crate::ui_text::ui_text!(
        "{path} 是链接，或者不是文件夹，不能在里面读写记忆",
        "{path} is a link or not a folder, so memory cannot be kept in it"
    )
}

/// A path on this computer or another, in the separators of that machine.
fn shown_path(root: &MemoryRoot, path: &Path) -> String {
    let text = path.to_string_lossy().into_owned();
    if root.remote().is_some() { text.replace('\\', "/") } else { text }
}

pub fn list_for_user(root: &MemoryRoot) -> Result<MemoryListing, String> {
    Ok(MemoryListing {
        folder: shown_path(root, &root.memory_dir()),
        documents: list_documents(root)?,
    })
}

fn local_fingerprint(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    hex_prefix(&Sha256::digest(bytes))
}

/// A memory's fingerprint and text, for a person.
fn text_for_user(root: &MemoryRoot, name: &str) -> Result<(String, String), String> {
    let (fingerprint, bytes) = read_file(root, name)
        .map_err(|error| crate::ui_text::ui_text!("无法读取 {name}：{error}", "Could not read {name}: {error}"))?
        .ok_or_else(|| gone(name))?;
    let text = String::from_utf8(bytes)
        .map_err(|_| crate::ui_text::ui_text!("{name} 不是 UTF-8 文本", "{name} is not UTF-8 text"))?;
    Ok((fingerprint, text))
}

pub fn open_for_user(root: &MemoryRoot, raw_name: &str) -> Result<OpenedMemory, String> {
    let name = normalize_document_name(raw_name)?;
    let (fingerprint, text) = text_for_user(root, &name)?;
    let parts = parts_of(&text);
    Ok(OpenedMemory {
        path: shown_path(root, &root.document_path(&name)),
        name,
        description: parts.description,
        content: parts.content.to_owned(),
        fingerprint,
    })
}

/// What someone typed, checked: the name and the description as they are kept.
fn typed_by_user(raw_name: &str, raw_description: &str, content: &str) -> Result<(String, String), String> {
    if raw_name.trim().is_empty() {
        return Err(crate::ui_text::pick("名字不能为空", "The name must not be empty").to_owned());
    }
    let name = normalize_document_name(raw_name).map_err(|_| {
        crate::ui_text::pick(
            "名字要能当文件名：不能有 / \\ : * ? \" < > |，不能以点开头，也不能以点结尾，最长 120 个字符",
            "The name must work as a file name: none of / \\ : * ? \" < > |, no dot at either end, at most 120 characters",
        )
        .to_owned()
    })?;
    let description = one_line(raw_description);
    if description.is_empty() {
        return Err(crate::ui_text::pick("描述不能为空", "The description must not be empty").to_owned());
    }
    if description.chars().count() > MAX_DESCRIPTION_CHARS {
        return Err(crate::ui_text::ui_text!(
            "描述最多 {MAX_DESCRIPTION_CHARS} 个字符",
            "The description must not exceed {MAX_DESCRIPTION_CHARS} characters"
        ));
    }
    if validate_content(content).is_err() {
        let limit = MAX_DOCUMENT_BYTES / 1024;
        return Err(crate::ui_text::ui_text!(
            "一条记忆最多 {limit} KB，也不能有空字符",
            "A memory holds at most {limit} KB and no null character"
        ));
    }
    Ok((name, description))
}

/// A failed write, in a person's words; `changed` is what a file that is not
/// the expected one means for this write.
fn said_to_user(root: &MemoryRoot, error: WriteError, changed: impl FnOnce() -> String) -> String {
    match error {
        WriteError::Changed => changed(),
        WriteError::Occupied => occupied_by_other(&shown_path(root, &root.memory_dir())),
        WriteError::Failed(error) => crate::ui_text::ui_text!("无法写入：{error}", "Could not write it: {error}"),
    }
}

fn name_taken(name: &str) -> String {
    crate::ui_text::ui_text!("已经有叫 {name} 的记忆了", "There is already a memory named {name}")
}

/// Writes down a new memory.
pub fn add_for_user(root: &MemoryRoot, raw_name: &str, raw_description: &str, content: &str) -> Result<OpenedMemory, String> {
    let (name, description) = typed_by_user(raw_name, raw_description, content)?;
    if let (MemoryTier::Project, MemoryPlace::Local(folder)) = (root.tier, &root.place) {
        // Its `.korat` is made on demand, the workspace itself is not.
        if let Some(workspace) = folder.parent().filter(|workspace| !workspace.is_dir()) {
            let workspace = workspace.display();
            return Err(crate::ui_text::ui_text!("{workspace} 不存在", "{workspace} does not exist"));
        }
    }
    as_only_writer(root, || {
        write_file(root, &name, ABSENT, &composed(&[], &description, content)).map_err(|error| said_to_user(root, error, || name_taken(&name)))
    })?;
    open_for_user(root, &name)
}

/// What a memory is to become, as someone typed it.
pub struct TypedMemory<'a> {
    pub name: &'a str,
    pub description: &'a str,
    pub content: &'a str,
}

/// Replaces a memory, its name included, unless its file is no longer the one
/// `fingerprint` was read from. A new name never takes another memory's file.
pub fn save_for_user(root: &MemoryRoot, raw_name: &str, fingerprint: &str, typed: TypedMemory<'_>) -> Result<OpenedMemory, String> {
    let was = normalize_document_name(raw_name)?;
    let (name, description) = typed_by_user(typed.name, typed.description, typed.content)?;
    as_only_writer(root, || {
        let (found, text) = text_for_user(root, &was)?;
        if found != fingerprint {
            return Err(changed_elsewhere(&was));
        }
        let text = composed(&parts_of(&text).front, &description, typed.content);
        if name == was {
            return write_file(root, &was, fingerprint, &text).map_err(|error| said_to_user(root, error, || changed_elsewhere(&was)));
        }
        if root.remote().is_none() && name.to_lowercase() == was.to_lowercase() {
            // One file under both names where names ignore case, as on most
            // Macs; elsewhere the new one may be another memory's.
            let (from, to) = (root.document_path(&was), root.document_path(&name));
            if to.exists() && fs::canonicalize(&from).ok() != fs::canonicalize(&to).ok() {
                return Err(name_taken(&name));
            }
            write_file(root, &was, fingerprint, &text).map_err(|error| said_to_user(root, error, || changed_elsewhere(&was)))?;
            return fs::rename(&from, &to).map_err(|error| said_to_user(root, WriteError::Failed(error.to_string()), String::new));
        }
        // Under the new name first: were the old one to go first, a failure in
        // between would lose the memory.
        write_file(root, &name, ABSENT, &text).map_err(|error| said_to_user(root, error, || name_taken(&name)))?;
        remove_file(root, &was, fingerprint).map_err(|error| {
            if let Ok(Some((written, _))) = read_file(root, &name) {
                let _ = remove_file(root, &name, &written);
            }
            said_to_user(root, error, || changed_elsewhere(&was))
        })
    })?;
    open_for_user(root, &name)
}

/// Deletes a memory, unless its file is no longer the one `fingerprint` was
/// read from.
pub fn delete_for_user(root: &MemoryRoot, raw_name: &str, fingerprint: &str) -> Result<(), String> {
    let name = normalize_document_name(raw_name)?;
    as_only_writer(root, || {
        remove_file(root, &name, fingerprint).map_err(|error| match error {
            WriteError::Failed(error) => crate::ui_text::ui_text!("无法删除 {name}：{error}", "Could not delete {name}: {error}"),
            error => said_to_user(root, error, || changed_elsewhere(&name)),
        })
    })
}

/// The memory of one level: the global folder's, or a workspace's own.
pub(crate) fn root_of_level(level: &crate::capabilities::ConfigLevel) -> Result<MemoryRoot, String> {
    let missing = || crate::ui_text::pick("无法确定用户主目录", "Could not find the home folder").to_owned();
    match (&level.workspace, &level.remote) {
        (None, _) => global_root(Some(&level.base)).ok_or_else(missing),
        (Some(_), None) => project_root(Some(&level.base)).ok_or_else(missing),
        (Some(_), Some(remote)) => Ok(remote_project_root(crate::remote_memory::RemoteMemoryPlace {
            shell: std::sync::Arc::new(remote.runner.clone()),
            machine: remote.machine.clone(),
            label: crate::remote_capabilities::machine_label(&remote.runner),
            root: remote.root.clone(),
        })),
    }
}

fn validate_content(content: &str) -> Result<(), String> {
    if content.len() > MAX_DOCUMENT_BYTES {
        return Err(format!(
            "Memory exceeds the {MAX_DOCUMENT_BYTES}-byte limit; split it into multiple memories"
        ));
    }
    if content.contains('\0') {
        return Err("Memory must not contain a NUL character".into());
    }
    Ok(())
}

/// One tier's memories as the conversation context carries them: a line of
/// name and description for each file there is. `None` when there is none.
pub fn read_list_context(root: &MemoryRoot) -> Option<String> {
    let listed = list_documents(root).unwrap_or_default();
    let mut out = String::new();
    for (at, memory) in listed.iter().enumerate() {
        let line = if memory.description.is_empty() {
            format!("- {}\n", memory.name)
        } else {
            format!("- {} — {}\n", memory.name, memory.description)
        };
        if out.len() + line.len() > MAX_LIST_BYTES {
            out.push_str(&format!("({} more, left out for length)\n", listed.len() - at));
            break;
        }
        out.push_str(&line);
    }
    (!out.is_empty()).then_some(out)
}

/// Delimiters framing the memory block in the conversation context. They let
/// the host recognize and replace its own block without re-parsing prose.
pub const MEMORY_CONTEXT_START: &str = "<korat-memory>";
pub const MEMORY_CONTEXT_END: &str = "</korat-memory>";

/// Assembles the memory block injected when the conversation enables memory,
/// from each tier's [`read_list_context`].
///
/// Global comes first and project second, so the more specific tier is nearest
/// the conversation. Returns `None` when both tiers are empty, so an enabled
/// toggle with nothing stored costs no context at all.
#[cfg(test)]
pub fn render_memory_context(
    global: Option<&str>,
    project: Option<&str>,
    profile: &PromptProfile,
) -> Option<String> {
    let project = project.map(|list| (profile.text(MemoryTier::Project.prompt_key()).to_owned(), list.to_owned()));
    render_memory_block(global, project.as_slice(), profile)
}

/// [`render_memory_context`] with any number of project lists, each under
/// its own name: one per workspace of the conversation that has memory.
fn render_memory_block(
    global: Option<&str>,
    projects: &[(String, String)],
    profile: &PromptProfile,
) -> Option<String> {
    if global.is_none() && projects.is_empty() {
        return None;
    }

    let mut out = String::from(MEMORY_CONTEXT_START);
    out.push('\n');
    out.push_str(profile.text(PromptKey::MemoryContextIntro));
    out.push('\n');
    if let Some(list) = global {
        push_tier(&mut out, profile.text(MemoryTier::Global.prompt_key()), list, profile);
    }
    for (name, list) in projects {
        push_tier(&mut out, name, list, profile);
    }
    out.push_str(MEMORY_CONTEXT_END);
    Some(out)
}

fn push_tier(out: &mut String, tier: &str, list: &str, profile: &PromptProfile) {
    out.push('\n');
    out.push_str(&profile.render(PromptKey::MemoryTierHeading, &[("tier", tier)]));
    out.push_str("\n\n");
    out.push_str(list);
}

/// Every memory tool name, both tiers.
///
/// Two verbs per tier, plus read. There is deliberately no list tool (every
/// name and description is already in context), no search tool (they are few
/// enough to scan), and no delete tool (removing a memory is the user's call, made on
/// the file itself, not something a model should do mid-turn).
///
/// This is the *broad* list: stripping, redaction and UI exclusion all address
/// memory as one family regardless of which tier a conversation turned on.
/// Granting tools is the opposite — it goes through [`tool_names_for_tier`],
/// because a conversation enables the two tiers independently.
pub const MEMORY_TOOL_NAMES: [&str; 6] = [
    "read_global_memory",
    "read_project_memory",
    "create_global_memory",
    "create_project_memory",
    "edit_global_memory",
    "edit_project_memory",
];

/// The three tools a conversation gains by enabling global memory.
pub const GLOBAL_MEMORY_TOOL_NAMES: [&str; 3] = [
    "read_global_memory",
    "create_global_memory",
    "edit_global_memory",
];

/// The three tools a conversation gains by enabling project memory.
pub const PROJECT_MEMORY_TOOL_NAMES: [&str; 3] = [
    "read_project_memory",
    "create_project_memory",
    "edit_project_memory",
];

/// The exact three tools of one tier. Grant paths use this instead of the
/// six-name list so an enabled tier can never drag the other one along.
pub fn tool_names_for_tier(tier: MemoryTier) -> [&'static str; 3] {
    match tier {
        MemoryTier::Global => GLOBAL_MEMORY_TOOL_NAMES,
        MemoryTier::Project => PROJECT_MEMORY_TOOL_NAMES,
    }
}

/// True when `tool_name` is one of the six memory tools.
pub fn is_memory_tool(tool_name: &str) -> bool {
    MEMORY_TOOL_NAMES.contains(&tool_name)
}

/// The tier a memory tool addresses, or `None` if it is not a memory tool.
pub fn tool_tier(tool_name: &str) -> Option<MemoryTier> {
    if !is_memory_tool(tool_name) {
        return None;
    }
    Some(if tool_name.contains("_global_") {
        MemoryTier::Global
    } else {
        MemoryTier::Project
    })
}

/// Which tiers the conversation turned on.
///
/// Deliberately distinct from *availability*: an enabled tier can still be
/// unresolvable (no home directory, no workspace on disk), and a disabled tier
/// is refused even though its directory is sitting right there. Keeping the two
/// apart is what lets an error say which of the two reasons applies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryTierAccess {
    pub global: bool,
    pub project: bool,
}

impl MemoryTierAccess {
    /// Both tiers open.
    pub const ALL: Self = Self {
        global: true,
        project: true,
    };

    pub fn allows(self, tier: MemoryTier) -> bool {
        match tier {
            MemoryTier::Global => self.global,
            MemoryTier::Project => self.project,
        }
    }
}

impl Default for MemoryTierAccess {
    fn default() -> Self {
        Self::ALL
    }
}

/// Host-resolved roots for one run. A tier absent here is unavailable for the
/// whole run, and its tools report that instead of writing somewhere else.
#[derive(Clone, Debug, Default)]
pub struct MemoryRoots {
    pub global: Option<MemoryRoot>,
    /// The project tier of each of the conversation's workspaces, in the
    /// conversation's order: every workspace keeps its own project memory in
    /// its own folder. Empty when no workspace has a directory.
    pub projects: Vec<ProjectMemory>,
    /// Which tiers this run is allowed to touch at all.
    pub access: MemoryTierAccess,
}

/// One workspace's project memory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectMemory {
    /// The conversation's number for the workspace: what the project memory
    /// tools' `workspace` argument names.
    pub workspace: u32,
    /// The workspace's folder as the model was told it, for the memory
    /// block's heading.
    pub path: String,
    pub root: MemoryRoot,
}

impl MemoryRoots {
    /// Resolves both tiers from the trusted home and workspace directories,
    /// recording which of them the conversation actually enabled.
    #[cfg(test)]
    pub fn resolve_enabled(
        home: Option<&Path>,
        workspace: Option<&Path>,
        access: MemoryTierAccess,
    ) -> Self {
        Self {
            global: global_root(home),
            projects: workspace
                .and_then(|workspace| {
                    project_root(Some(workspace)).map(|root| ProjectMemory {
                        workspace: 1,
                        path: workspace.to_string_lossy().into_owned(),
                        root,
                    })
                })
                .into_iter()
                .collect(),
            access,
        }
    }

    /// Workspace 1's project tier, or the first workspace's that has one.
    pub fn project(&self) -> Option<&MemoryRoot> {
        self.projects.first().map(|project| &project.root)
    }

    /// The project tier of workspace `member` (`None`: the first).
    fn project_of(&self, member: Option<u32>) -> Option<&MemoryRoot> {
        match member {
            None => self.project(),
            Some(member) => self
                .projects
                .iter()
                .find(|project| project.workspace == member)
                .map(|project| &project.root),
        }
    }

    fn tier(&self, tier: MemoryTier, member: Option<u32>) -> Result<&MemoryRoot, String> {
        // A disabled tier fails before availability is even consulted, so the
        // message never blames a missing directory for a switch the user left
        // off.
        if !self.access.allows(tier) {
            return Err(format!(
                "{} is not enabled for this conversation; enable it in conversation settings and try again",
                tier.label()
            ));
        }
        match tier {
            MemoryTier::Global => self
                .global
                .as_ref()
                .ok_or_else(|| "Global memory is unavailable because the host did not resolve a user home directory".to_owned()),
            MemoryTier::Project => match (self.project_of(member), member) {
                (Some(root), _) => Ok(root),
                (None, None) => Err("Project memory is unavailable because this conversation is not bound to a workspace directory on disk".to_owned()),
                (None, Some(member)) => Err(format!(
                    "There is no project memory of workspace {member}. This conversation's project memories are those of workspaces {}.",
                    self.projects
                        .iter()
                        .map(|project| project.workspace.to_string())
                        .collect::<Vec<_>>()
                        .join(", ")
                )),
            },
        }
    }

    /// Builds the always-on memory block for the conversation context.
    ///
    /// Only enabled tiers are read. A disabled tier contributes nothing, so
    /// turning a tier off is observable in the context, not just in the tool
    /// list.
    ///
    /// With more than one workspace, each workspace's project memories stand
    /// under their own heading, naming the workspace by its number and folder.
    /// Those of workspaces on other machines are read there, all at once.
    pub fn render_context(&self, profile: &PromptProfile) -> Option<String> {
        let global = self
            .global
            .as_ref()
            .filter(|_| self.access.allows(MemoryTier::Global))
            .and_then(read_list_context);
        let projects = if self.access.allows(MemoryTier::Project) {
            let lists = std::thread::scope(|scope| {
                self.projects
                    .iter()
                    .map(|project| scope.spawn(|| read_list_context(&project.root)))
                    .collect::<Vec<_>>()
                    .into_iter()
                    .map(|worker| worker.join().ok().flatten())
                    .collect::<Vec<_>>()
            });
            let several = self.projects.len() > 1;
            self.projects
                .iter()
                .zip(lists)
                .filter_map(|(project, list)| {
                    let name = if several {
                        profile.render(
                            PromptKey::MemoryTierProjectOfWorkspace,
                            &[
                                ("workspace", &project.workspace.to_string()),
                                ("path", &project.path),
                            ],
                        )
                    } else {
                        profile.text(MemoryTier::Project.prompt_key()).to_owned()
                    };
                    list.map(|list| (name, list))
                })
                .collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        render_memory_block(global.as_deref(), &projects, profile)
    }
}

/// Executes one memory tool call.
///
/// Every argument is a plain name or text; the tier comes from the
/// tool name and the directory comes from `roots`. No caller-supplied path
/// ever reaches the filesystem.
pub fn execute_tool(
    roots: &MemoryRoots,
    tool_name: &str,
    input: &JsonObject,
    profile: &PromptProfile,
) -> Result<String, String> {
    let tier = tool_tier(tool_name).ok_or_else(|| format!("Unknown memory tool: {tool_name}"))?;
    // A project memory tool names the workspace whose memory it means when the
    // conversation has more than one; absent is workspace 1's.
    let member = match tier {
        MemoryTier::Global => None,
        MemoryTier::Project => crate::tool_executor::workspace_argument(input)?,
    };
    let root = roots.tier(tier, member)?;

    match tool_name {
        "read_global_memory" | "read_project_memory" => {
            read_document(root, &required_text(input, "name")?).map(|memory| memory.content)
        }
        "create_global_memory" | "create_project_memory" => {
            let document = create_document(
                root,
                &required_text(input, "name")?,
                &required_text(input, "content")?,
                &required_text(input, "description")?,
            )?;
            Ok(profile.render(
                PromptKey::MemoryCreated,
                &[
                    ("tier", profile.text(tier.prompt_key())),
                    ("name", &document.name),
                ],
            ))
        }
        "edit_global_memory" | "edit_project_memory" => {
            let document = edit_document(
                root,
                &required_text(input, "name")?,
                &required_text(input, "old_text")?,
                &required_text(input, "new_text")?,
                &required_text(input, "description")?,
            )?;
            Ok(profile.render(
                PromptKey::MemoryUpdated,
                &[
                    ("tier", profile.text(tier.prompt_key())),
                    ("name", &document.name),
                ],
            ))
        }
        other => Err(format!("Unknown memory tool: {other}")),
    }
}

fn required_text(input: &JsonObject, field: &str) -> Result<String, String> {
    match input.get(field) {
        Some(serde_json::Value::String(value)) => Ok(value.clone()),
        Some(serde_json::Value::Null) | None => Err(format!("Missing argument: {field}")),
        Some(_) => Err(format!("Argument {field} must be a string")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        sync::atomic::{AtomicU64, Ordering},
        time::{SystemTime, UNIX_EPOCH},
    };

    static SEQUENCE: AtomicU64 = AtomicU64::new(0);

    struct TempTree {
        root: PathBuf,
    }

    impl TempTree {
        fn new(label: &str) -> Self {
            let nonce = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let sequence = SEQUENCE.fetch_add(1, Ordering::Relaxed);
            let root = std::env::temp_dir().join(format!(
                "korat-memory-{}-{label}-{nonce}-{sequence}",
                std::process::id()
            ));
            fs::create_dir_all(&root).unwrap();
            Self { root }
        }

        fn global(&self) -> MemoryRoot {
            global_root(Some(&self.root.join("home"))).unwrap()
        }

        fn project(&self) -> MemoryRoot {
            project_root(Some(&self.root.join("workspace"))).unwrap()
        }
    }

    impl Drop for TempTree {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    fn listed(root: &MemoryRoot) -> Vec<(String, String)> {
        list_documents(root).unwrap().into_iter().map(|memory| (memory.name, memory.description)).collect()
    }

    fn pair(name: &str, description: &str) -> (String, String) {
        (name.to_owned(), description.to_owned())
    }

    fn typed<'a>(name: &'a str, description: &'a str, content: &'a str) -> TypedMemory<'a> {
        TypedMemory { name, description, content }
    }

    /// What a person does to a tier in its window: everything there is listed
    /// by name, a save replaces description and content, a delete the file.
    #[test]
    fn a_person_lists_opens_saves_and_deletes_whole_memories() {
        let tree = TempTree::new("by-hand");
        let root = tree.project();
        assert_eq!(list_for_user(&root).unwrap(), MemoryListing { folder: root.memory_dir().to_string_lossy().into_owned(), documents: Vec::new() });
        create_document(&root, "style", "tabs", "how to write").unwrap();
        create_document(&root, "build", "cargo test", "how to build").unwrap();
        fs::write(root.document_path("Stray"), "no description").unwrap();
        fs::write(root.memory_dir().join("notes.txt"), "not a memory").unwrap();
        fs::write(root.memory_dir().join("twice.md.md"), "no name reaches it").unwrap();
        assert_eq!(listed(&root), [pair("build", "how to build"), pair("Stray", ""), pair("style", "how to write")]);

        let opened = open_for_user(&root, "build").unwrap();
        assert_eq!((opened.content.as_str(), opened.description.as_str()), ("cargo test", "how to build"));
        assert_eq!(Path::new(&opened.path), root.document_path("build"));

        let saved = save_for_user(&root, "build", &opened.fingerprint, typed("build", " how to\nbuild it ", "cargo test --all")).unwrap();
        assert_eq!((saved.content.as_str(), saved.description.as_str()), ("cargo test --all", "how to build it"));
        assert_ne!(saved.fingerprint, opened.fingerprint);
        // One put there by hand gets its description with its first save.
        let stray = open_for_user(&root, "Stray").unwrap();
        assert_eq!((stray.content.as_str(), stray.description.as_str()), ("no description", ""));
        save_for_user(&root, "Stray", &stray.fingerprint, typed("Stray", "found again", "no description")).unwrap();
        assert_eq!(listed(&root)[1], pair("Stray", "found again"));

        delete_for_user(&root, "build", &saved.fingerprint).unwrap();
        assert!(!root.document_path("build").exists());
        assert_eq!(listed(&root), [pair("Stray", "found again"), pair("style", "how to write")]);
        assert!(open_for_user(&root, "build").is_err());
    }

    #[test]
    fn a_person_adds_a_memory_under_its_name_and_never_over_one_there() {
        let tree = TempTree::new("by-hand-new");
        let root = tree.project();
        fs::create_dir_all(root.root().parent().unwrap()).unwrap();
        let first = add_for_user(&root, " 数字.md ", " answer\nin numbers ", "**Always**").unwrap();
        assert_eq!((first.name.as_str(), first.description.as_str(), first.content.as_str()), ("数字", "answer in numbers", "**Always**"));
        assert_eq!(fs::read_to_string(root.memory_dir().join("数字.md")).unwrap(), "---\ndescription: answer in numbers\n---\n\n**Always**");
        assert!(add_for_user(&root, "数字", "another", "x").is_err(), "taken");
        assert_eq!(read_document(&root, "数字").unwrap().content, "**Always**");
        assert!(add_for_user(&root, "", "description", "text").is_err(), "a name is needed");
        assert!(add_for_user(&root, "a/b", "description", "text").is_err());
        assert!(add_for_user(&root, "empty", "  ", "text").is_err(), "a description is needed");
        assert_eq!(listed(&root).len(), 1);

        let gone = project_root(Some(&root.memory_dir().join("no such workspace"))).unwrap();
        assert!(add_for_user(&gone, "x", "x", "x").is_err());
        assert!(!gone.root().parent().unwrap().exists(), "nothing was made in its place");
    }

    /// The name is the file's: another name moves the file, and never over
    /// another memory's.
    #[test]
    fn a_memory_named_anew_moves_its_file() {
        let tree = TempTree::new("rename");
        let root = tree.global();
        create_document(&root, "build", "cargo test", "how to build").unwrap();
        create_document(&root, "style", "tabs", "how to write").unwrap();
        let opened = open_for_user(&root, "build").unwrap();
        assert!(save_for_user(&root, "build", &opened.fingerprint, typed("style", "mine", "mine")).is_err(), "taken");
        assert_eq!(listed(&root), [pair("build", "how to build"), pair("style", "how to write")]);

        let moved = save_for_user(&root, "build", &opened.fingerprint, typed("tests", "how to test", "cargo test --all")).unwrap();
        assert_eq!((moved.name.as_str(), moved.content.as_str()), ("tests", "cargo test --all"));
        assert_eq!(listed(&root), [pair("style", "how to write"), pair("tests", "how to test")]);
        assert!(!root.document_path("build").exists());

        // Only its case: one file where names ignore case, and still one.
        let moved = save_for_user(&root, "tests", &moved.fingerprint, typed("Tests", "how to test", "x")).unwrap();
        assert_eq!(moved.name, "Tests");
        assert_eq!(listed(&root), [pair("style", "how to write"), pair("Tests", "how to test")]);

        // Changed since it was opened: it stays where it is.
        edit_document(&root, "Tests", "x", "y", "how to test").unwrap();
        assert!(save_for_user(&root, "Tests", &moved.fingerprint, typed("other", "mine", "mine")).is_err());
        assert_eq!(listed(&root), [pair("style", "how to write"), pair("Tests", "how to test")]);
        assert_eq!(read_document(&root, "Tests").unwrap().content, "y");
    }

    /// The model may write a document while its text is open in the window:
    /// neither a save nor a delete goes over what it wrote.
    #[test]
    fn a_document_changed_meanwhile_is_neither_saved_over_nor_deleted() {
        let tree = TempTree::new("by-hand-race");
        let root = tree.global();
        create_document(&root, "build", "cargo test", "how to build").unwrap();
        let opened = open_for_user(&root, "build").unwrap();
        edit_document(&root, "build", "cargo", "just", "how to build").unwrap();
        assert!(save_for_user(&root, "build", &opened.fingerprint, typed("build", "mine", "mine")).is_err());
        assert!(delete_for_user(&root, "build", &opened.fingerprint).is_err());
        assert_eq!(read_document(&root, "build").unwrap().content, "just test");
        assert_eq!(listed(&root), [pair("build", "how to build")]);
        let now = open_for_user(&root, "build").unwrap();
        assert!(save_for_user(&root, "build", &now.fingerprint, typed("build", "  ", "text")).is_err(), "a description is needed");
        assert!(save_for_user(&root, "../out", &now.fingerprint, typed("out", "line", "text")).is_err());
        assert!(save_for_user(&root, "build", &now.fingerprint, typed("../out", "line", "text")).is_err());
    }

    #[test]
    fn roots_resolve_to_the_documented_two_tier_layout() {
        let tree = TempTree::new("layout");
        let global = tree.global();
        assert_eq!(global.tier(), MemoryTier::Global);
        assert_eq!(
            global.document_path("build"),
            tree.root.join("home/.korat/agent/memory/build.md")
        );

        let project = tree.project();
        assert_eq!(project.tier(), MemoryTier::Project);
        assert_eq!(
            project.document_path("build"),
            tree.root.join("workspace/.korat/memory/build.md")
        );

        // A missing home or an unstable workspace makes that tier unavailable
        // rather than silently redirecting it somewhere writable.
        assert!(global_root(None).is_none());
        assert!(project_root(None).is_none());
    }

    #[test]
    fn document_names_accept_bare_stems_and_reject_every_escape() {
        assert_eq!(normalize_document_name("notes").unwrap(), "notes");
        assert_eq!(normalize_document_name("notes.md").unwrap(), "notes");
        assert_eq!(normalize_document_name(" notes.MD ").unwrap(), "notes");
        assert_eq!(normalize_document_name("café").unwrap(), "café");

        for rejected in [
            "",
            "   ",
            ".md",
            "..",
            ".",
            ".hidden",
            "a/b",
            "a\\b",
            "../escape",
            "C:notes",
            "notes:stream",
            "notes.",
            "notes .md",
            "no<te",
            "no|te",
            "no*te",
        ] {
            assert!(
                normalize_document_name(rejected).is_err(),
                "{rejected:?} must be rejected"
            );
        }
        assert!(normalize_document_name("notes\0.md").is_err());
        assert!(normalize_document_name(&"a".repeat(MAX_NAME_CHARS + 1)).is_err());
    }

    /// A file is taken apart into exactly what was put together, whatever the
    /// two hold; the front matter's other keys stay.
    #[test]
    fn a_file_reads_back_as_it_was_written() {
        for description in ["how to build", "用中文：写“数字”", "key: value # not a comment", "- [a](b)", "\"quoted\"", "true", "42", "'", "a \\ b"] {
            for content in ["", "text", "\ntext\n", "---\ndescription: not this\n---\n\nbody", "a\r\nb\r\n", "\n\n"] {
                let file = composed(&[], description, content);
                let parts = parts_of(&file);
                assert_eq!((parts.description.as_str(), parts.content), (description, content), "{file:?}");
            }
        }
        let by_hand = "---\nname: build\ndescription: |\n  two\n  lines\nmetadata:\n  type: project\n---\nbody";
        let parts = parts_of(by_hand);
        assert_eq!((parts.description.as_str(), parts.content), ("two lines", "body"));
        assert_eq!(
            composed(&parts.front, "one line", "new body"),
            "---\nname: build\ndescription: one line\nmetadata:\n  type: project\n---\n\nnew body"
        );
        let plain = parts_of("# Only a heading\n\n---\n");
        assert_eq!((plain.description.as_str(), plain.content), ("", "# Only a heading\n\n---\n"));
    }

    /// The description is read from the beginning of the file, however long
    /// what follows is.
    #[test]
    fn a_long_memory_is_listed_from_its_beginning() {
        let tree = TempTree::new("long");
        let root = tree.global();
        let description = "长".repeat(MAX_DESCRIPTION_CHARS);
        create_document(&root, "long", &"长".repeat(MAX_DOCUMENT_BYTES / "长".len()), &description).unwrap();
        assert_eq!(listed(&root), [pair("long", &description)]);
        assert_eq!(read_document(&root, "long").unwrap().content.len(), MAX_DOCUMENT_BYTES / 3 * 3);
    }

    #[test]
    fn create_writes_one_file_that_holds_the_description_too() {
        let tree = TempTree::new("create");
        let root = tree.global();

        let created = create_document(
            &root,
            "build",
            "cargo test requires the project's bundled environment.",
            "build command",
        )
        .unwrap();
        assert_eq!(created.name, "build");
        let file = "---\ndescription: build command\n---\n\ncargo test requires the project's bundled environment.";
        assert_eq!(fs::read_to_string(root.memory_dir().join("build.md")).unwrap(), file);
        // The file is all there is.
        assert_eq!(fs::read_dir(root.memory_dir()).unwrap().count(), 1);

        // Re-creating must not clobber; the model is told to edit instead.
        let error =
            create_document(&root, "build", "other content", "other description").unwrap_err();
        assert!(error.contains("already exists"));
        assert_eq!(fs::read_to_string(root.memory_dir().join("build.md")).unwrap(), file);
    }

    #[test]
    fn create_requires_a_usable_description() {
        let tree = TempTree::new("description");
        let root = tree.global();
        assert!(create_document(&root, "a", "body", "   ").is_err());
        assert!(
            create_document(&root, "a", "body", &"x".repeat(MAX_DESCRIPTION_CHARS + 1)).is_err()
        );
        assert!(!root.memory_dir().join("a.md").exists());
    }

    #[test]
    fn edit_replaces_a_unique_match_and_refreshes_the_description() {
        let tree = TempTree::new("edit");
        let root = tree.project();
        create_document(&root, "notes", "The port is 3000.\nOther content.", "port").unwrap();

        let edited = edit_document(&root, "notes", "3000", "4000", "development port").unwrap();
        assert_eq!(edited.content, "The port is 4000.\nOther content.");
        assert_eq!(listed(&root), [pair("notes", "development port")]);
        // The description is not part of what is edited.
        assert!(edit_document(&root, "notes", "development", "x", "x").is_err());
    }

    #[test]
    fn edit_refuses_ambiguous_missing_and_empty_matches() {
        let tree = TempTree::new("edit-guard");
        let root = tree.project();
        create_document(
            &root,
            "notes",
            "same paragraph\nsame paragraph",
            "duplicate",
        )
        .unwrap();

        let ambiguous = edit_document(&root, "notes", "same paragraph", "replacement", "duplicate")
            .unwrap_err();
        assert!(ambiguous.contains("occurs 2 times"), "{ambiguous}");
        assert!(edit_document(&root, "notes", "missing", "x", "duplicate").is_err());
        assert!(edit_document(&root, "notes", "", "x", "duplicate").is_err());
        assert!(edit_document(
            &root,
            "notes",
            "same paragraph",
            "same paragraph",
            "duplicate"
        )
        .is_err());
        assert!(edit_document(&root, "missing", "a", "b", "duplicate").is_err());

        // Every rejected edit left the document byte-identical.
        assert_eq!(
            read_document(&root, "notes").unwrap().content,
            "same paragraph\nsame paragraph"
        );
    }

    #[test]
    fn reading_a_missing_document_names_the_tier_without_leaking_a_path() {
        let tree = TempTree::new("read-missing");
        let root = tree.global();
        let error = read_document(&root, "absent").unwrap_err();
        assert!(error.contains("absent"));
        assert!(error.contains("global memory"));
        assert!(!error.contains(".korat"));
    }

    #[test]
    fn oversized_documents_are_refused() {
        let tree = TempTree::new("oversize");
        let root = tree.global();
        let huge = "x".repeat(MAX_DOCUMENT_BYTES + 1);
        assert!(create_document(&root, "big", &huge, "too large").is_err());
        assert!(!root.memory_dir().join("big.md").exists());
    }

    #[test]
    fn context_carries_names_and_descriptions_but_never_contents_or_korat_md() {
        let tree = TempTree::new("context");
        let global = tree.global();
        let project = tree.project();
        let profile = PromptProfile::builtin();
        fs::create_dir_all(global.memory_dir()).unwrap();
        fs::create_dir_all(project.memory_dir()).unwrap();
        // The instruction loader sends these; the memory block must not send
        // them a second time.
        fs::write(tree.root.join("home/.korat/agent/KORAT.md"), "global standing instruction").unwrap();
        fs::write(tree.root.join("workspace/.korat/KORAT.md"), "project standing instruction").unwrap();
        create_document(&global, "g", "global memory body", "global entry").unwrap();
        create_document(&project, "p", "project memory body", "project entry").unwrap();
        create_document(&project, "a", "another body", "another entry").unwrap();
        fs::write(project.document_path("by-hand"), "no description body").unwrap();

        let rendered = render_memory_context(
            read_list_context(&global).as_deref(),
            read_list_context(&project).as_deref(),
            &profile,
        )
        .unwrap();
        // All of it: global before project, so the more specific tier sits
        // closest to the conversation.
        assert_eq!(
            rendered,
            format!(
                "{MEMORY_CONTEXT_START}\n{}\n\n## Global memory\n\n- g — global entry\n\n## Project memory\n\n- a — another entry\n- by-hand\n- p — project entry\n{MEMORY_CONTEXT_END}",
                profile.text(PromptKey::MemoryContextIntro)
            )
        );
    }

    #[test]
    fn a_list_too_long_for_the_context_says_what_it_leaves_out() {
        let tree = TempTree::new("long-list");
        let root = tree.global();
        fs::create_dir_all(root.memory_dir()).unwrap();
        for at in 0..250 {
            fs::write(root.document_path(&format!("m{at:03}")), composed(&[], &"x".repeat(300), "body")).unwrap();
        }
        let list = read_list_context(&root).unwrap();
        assert!(list.len() < MAX_LIST_BYTES + 100);
        let lines = list.lines().filter(|line| line.starts_with("- m")).count();
        assert!(lines > 100 && list.ends_with(&format!("({} more, left out for length)\n", 250 - lines)), "{lines}");
    }

    #[test]
    fn context_is_absent_when_nothing_is_stored() {
        let tree = TempTree::new("empty-context");
        let profile = PromptProfile::builtin();
        assert_eq!(read_list_context(&tree.global()), None);
        assert!(render_memory_context(None, None, &profile).is_none());

        let root = tree.global();
        fs::create_dir_all(root.memory_dir()).unwrap();
        assert_eq!(read_list_context(&root), None);
    }

    #[test]
    fn what_changes_outside_korat_is_in_the_context_at_once() {
        let tree = TempTree::new("changed-outside");
        let root = tree.project();
        create_document(&root, "kept", "kept body", "kept entry").unwrap();
        create_document(&root, "gone", "gone body", "gone entry").unwrap();

        fs::remove_file(root.document_path("gone")).unwrap();
        fs::write(root.document_path("new"), "---\ndescription: by hand\n---\nbody").unwrap();
        assert_eq!(read_list_context(&root).unwrap(), "- kept — kept entry\n- new — by hand\n");
        assert_eq!(read_document(&root, "new").unwrap().content, "body");
    }

    #[test]
    fn writing_memory_leaves_no_lock_file_in_the_tier() {
        let tree = TempTree::new("no-lock-in-tier");
        let root = tree.project();
        fs::create_dir_all(root.memory_dir()).unwrap();
        // One an earlier build left behind goes on the next write.
        fs::write(root.memory_dir().join(LEGACY_MUTATION_LOCK_NAME), "").unwrap();

        create_document(&root, "notes", "body", "entry").unwrap();
        edit_document(&root, "notes", "body", "new body", "entry").unwrap();

        let mut names = fs::read_dir(root.memory_dir())
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect::<Vec<_>>();
        names.sort();
        assert_eq!(names, ["notes.md"]);
    }

    #[test]
    fn the_two_tiers_are_independent_namespaces() {
        let tree = TempTree::new("tiers");
        let global = tree.global();
        let project = tree.project();

        create_document(&global, "notes", "global version", "global").unwrap();
        create_document(&project, "notes", "project version", "project").unwrap();

        assert_eq!(
            read_document(&global, "notes").unwrap().content,
            "global version"
        );
        assert_eq!(
            read_document(&project, "notes").unwrap().content,
            "project version"
        );

        edit_document(
            &project,
            "notes",
            "project version",
            "updated project version",
            "project",
        )
        .unwrap();
        assert_eq!(
            read_document(&global, "notes").unwrap().content,
            "global version"
        );
    }

    fn input(pairs: &[(&str, &str)]) -> serde_json::Map<String, serde_json::Value> {
        pairs
            .iter()
            .map(|(key, value)| {
                (
                    (*key).to_owned(),
                    serde_json::Value::String((*value).to_owned()),
                )
            })
            .collect()
    }

    #[test]
    fn tool_names_map_to_exactly_one_tier_each() {
        assert_eq!(MEMORY_TOOL_NAMES.len(), 6);
        for name in MEMORY_TOOL_NAMES {
            assert!(is_memory_tool(name), "{name}");
        }
        assert_eq!(tool_tier("read_global_memory"), Some(MemoryTier::Global));
        assert_eq!(tool_tier("create_global_memory"), Some(MemoryTier::Global));
        assert_eq!(tool_tier("edit_global_memory"), Some(MemoryTier::Global));
        assert_eq!(tool_tier("read_project_memory"), Some(MemoryTier::Project));
        assert_eq!(
            tool_tier("create_project_memory"),
            Some(MemoryTier::Project)
        );
        assert_eq!(tool_tier("edit_project_memory"), Some(MemoryTier::Project));

        // The per-tier trios partition the broad list exactly: every name
        // belongs to its own tier and to no other, so granting one tier can
        // never widen into the other.
        for tier in [MemoryTier::Global, MemoryTier::Project] {
            for name in tool_names_for_tier(tier) {
                assert!(MEMORY_TOOL_NAMES.contains(&name), "{name}");
                assert_eq!(tool_tier(name), Some(tier), "{name}");
            }
        }
        assert_eq!(
            GLOBAL_MEMORY_TOOL_NAMES.len() + PROJECT_MEMORY_TOOL_NAMES.len(),
            MEMORY_TOOL_NAMES.len()
        );

        // Retired tools from the model-owned SQLite era must not resolve.
        for retired in [
            "memory_list",
            "memory_read",
            "memory_search",
            "memory_upsert",
            "memory_delete",
        ] {
            assert!(!is_memory_tool(retired), "{retired}");
            assert_eq!(tool_tier(retired), None);
        }
    }

    #[test]
    fn a_disabled_tier_contributes_no_context_and_refuses_its_own_tools() {
        let tree = TempTree::new("tier-switches");
        let home = tree.root.join("home");
        let workspace = tree.root.join("workspace");
        let profile = PromptProfile::builtin();
        for root in [tree.global(), tree.project()] {
            fs::create_dir_all(root.memory_dir()).unwrap();
        }
        create_document(&tree.global(), "g", "global body", "global entry").unwrap();
        create_document(&tree.project(), "p", "project body", "project entry").unwrap();

        let global_only = MemoryRoots::resolve_enabled(
            Some(&home),
            Some(&workspace),
            MemoryTierAccess {
                global: true,
                project: false,
            },
        );
        let rendered = global_only.render_context(&profile).unwrap();
        assert!(rendered.contains("- g — global entry"));
        // Not one byte of the disabled tier.
        assert!(!rendered.contains("project entry"));
        assert!(!rendered.contains("Project memory"));
        for name in PROJECT_MEMORY_TOOL_NAMES {
            let error = execute_tool(
                &global_only,
                name,
                &input(&[
                    ("name", "p"),
                    ("content", "x"),
                    ("description", "x"),
                    ("old_text", "project body"),
                    ("new_text", "replacement"),
                ]),
                &profile,
            )
            .unwrap_err();
            assert!(
                error.contains("project memory is not enabled"),
                "{name}: {error}"
            );
        }
        assert_eq!(
            execute_tool(
                &global_only,
                "read_global_memory",
                &input(&[("name", "g")]),
                &profile,
            )
            .unwrap(),
            "global body"
        );

        // The mirror image, and then both off: no block at all.
        let project_only = MemoryRoots::resolve_enabled(
            Some(&home),
            Some(&workspace),
            MemoryTierAccess {
                global: false,
                project: true,
            },
        );
        let rendered = project_only.render_context(&profile).unwrap();
        assert!(rendered.contains("- p — project entry"));
        assert!(!rendered.contains("global entry"));
        let error = execute_tool(
            &project_only,
            "read_global_memory",
            &input(&[("name", "g")]),
            &profile,
        )
        .unwrap_err();
        assert!(error.contains("global memory is not enabled"), "{error}");

        let none = MemoryRoots::resolve_enabled(
            Some(&home),
            Some(&workspace),
            MemoryTierAccess {
                global: false,
                project: false,
            },
        );
        assert!(none.render_context(&profile).is_none());
        for name in MEMORY_TOOL_NAMES {
            assert!(
                execute_tool(&none, name, &input(&[("name", "g")]), &profile).is_err(),
                "{name}"
            );
        }

        // A disabled tier is refused even though its directory exists, and the
        // message says so rather than blaming a missing directory.
        let unavailable = MemoryRoots::resolve_enabled(None, None, MemoryTierAccess::ALL);
        assert!(unavailable
            .tier(MemoryTier::Global, None)
            .unwrap_err()
            .contains("unavailable"));
    }

    #[test]
    fn the_dispatcher_round_trips_create_read_and_edit_per_tier() {
        let tree = TempTree::new("dispatch");
        let roots = MemoryRoots::resolve_enabled(
            Some(&tree.root.join("home")),
            Some(&tree.root.join("workspace")),
            MemoryTierAccess::ALL,
        );
        let profile = PromptProfile::builtin();

        for (create, read, edit, tier) in [
            (
                "create_global_memory",
                "read_global_memory",
                "edit_global_memory",
                "Global memory",
            ),
            (
                "create_project_memory",
                "read_project_memory",
                "edit_project_memory",
                "Project memory",
            ),
        ] {
            assert_eq!(
                execute_tool(
                    &roots,
                    create,
                    &input(&[
                        ("name", "build"),
                        ("content", "port 3000"),
                        ("description", "build"),
                    ]),
                    &profile,
                )
                .unwrap(),
                format!("Created build in {tier}.")
            );
            assert_eq!(
                execute_tool(&roots, read, &input(&[("name", "build")]), &profile).unwrap(),
                "port 3000"
            );

            assert_eq!(
                execute_tool(
                    &roots,
                    edit,
                    &input(&[
                        ("name", "build.md"),
                        ("old_text", "3000"),
                        ("new_text", "4000"),
                        ("description", "build port"),
                    ]),
                    &profile,
                )
                .unwrap(),
                format!("Updated build in {tier}.")
            );
            assert_eq!(
                execute_tool(&roots, read, &input(&[("name", "build")]), &profile).unwrap(),
                "port 4000"
            );
        }

        // Both tiers now hold their own build, and the context shows both
        // descriptions without either content.
        let rendered = roots.render_context(&profile).unwrap();
        assert_eq!(
            rendered
                .matches("- build — build port\n")
                .count(),
            2
        );
        assert!(!rendered.contains("port 4000"));
    }

    #[test]
    fn an_unavailable_tier_fails_closed_instead_of_using_the_other_one() {
        let tree = TempTree::new("unavailable");
        let profile = PromptProfile::builtin();
        // No workspace: project memory is unavailable for the whole run.
        let roots = MemoryRoots::resolve_enabled(
            Some(&tree.root.join("home")),
            None,
            MemoryTierAccess::ALL,
        );

        let error = execute_tool(
            &roots,
            "create_project_memory",
            &input(&[("name", "a"), ("content", "b"), ("description", "c")]),
            &profile,
        )
        .unwrap_err();
        assert!(error.contains("Project memory is unavailable"), "{error}");
        assert!(execute_tool(
            &roots,
            "read_project_memory",
            &input(&[("name", "a")]),
            &profile,
        )
        .is_err());

        // Nothing leaked into the global tier.
        assert!(execute_tool(
            &roots,
            "read_global_memory",
            &input(&[("name", "a")]),
            &profile,
        )
        .is_err());
        assert!(roots.render_context(&profile).is_none());

        // And the symmetric case: no home means no global tier.
        let project_only = MemoryRoots::resolve_enabled(
            None,
            Some(&tree.root.join("workspace")),
            MemoryTierAccess::ALL,
        );
        let error = execute_tool(
            &project_only,
            "read_global_memory",
            &input(&[("name", "a")]),
            &profile,
        )
        .unwrap_err();
        assert!(error.contains("Global memory is unavailable"), "{error}");
    }

    #[test]
    fn the_dispatcher_rejects_missing_and_mistyped_arguments() {
        let tree = TempTree::new("arguments");
        let roots = MemoryRoots::resolve_enabled(
            Some(&tree.root.join("home")),
            None,
            MemoryTierAccess::ALL,
        );
        let profile = PromptProfile::builtin();

        assert!(execute_tool(&roots, "read_global_memory", &input(&[]), &profile).is_err());
        // create requires a description: it is what later runs see.
        assert!(execute_tool(
            &roots,
            "create_global_memory",
            &input(&[("name", "a"), ("content", "b")]),
            &profile,
        )
        .is_err());

        let mut mistyped = serde_json::Map::new();
        mistyped.insert("name".into(), serde_json::Value::from(7));
        let error = execute_tool(&roots, "read_global_memory", &mistyped, &profile).unwrap_err();
        assert!(error.contains("must be a string"), "{error}");

        assert!(execute_tool(&roots, "memory_upsert", &input(&[]), &profile).is_err());
    }

    /// The model has every description from the context: what it reads is the
    /// content and nothing else, and no result says a description again.
    #[test]
    fn a_description_reaches_the_model_only_through_the_context() {
        let tree = TempTree::new("once");
        let roots = MemoryRoots::resolve_enabled(None, Some(&tree.root.join("workspace")), MemoryTierAccess::ALL);
        let profile = PromptProfile::builtin();
        let call = |tool: &str, pairs: &[(&str, &str)]| execute_tool(&roots, tool, &input(pairs), &profile);

        let created = call("create_project_memory", &[("name", "build"), ("content", "port 3000\n"), ("description", "THE DESCRIPTION")]).unwrap();
        assert!(!created.contains("DESCRIPTION"), "{created}");
        assert_eq!(call("read_project_memory", &[("name", "build")]).unwrap(), "port 3000\n");
        let edited = call("edit_project_memory", &[("name", "build"), ("old_text", "3000"), ("new_text", "4000"), ("description", "THE DESCRIPTION")]).unwrap();
        assert!(!edited.contains("DESCRIPTION"), "{edited}");
        assert_eq!(call("read_project_memory", &[("name", "build")]).unwrap(), "port 4000\n");
        let missing = call("read_project_memory", &[("name", "port")]).unwrap_err();
        assert!(!missing.contains("DESCRIPTION"), "{missing}");
        assert_eq!(roots.render_context(&profile).unwrap().matches("THE DESCRIPTION").count(), 1);
    }

    /// A missing name is answered with the names there are.
    #[test]
    fn a_missing_name_says_what_the_tier_holds() {
        let tree = TempTree::new("missing");
        let roots = MemoryRoots::resolve_enabled(None, Some(&tree.root.join("workspace")), MemoryTierAccess::ALL);
        let profile = PromptProfile::builtin();
        let read = |name: &str| execute_tool(&roots, "read_project_memory", &input(&[("name", name)]), &profile);

        // Nothing stored yet: not even the memory directory exists.
        assert_eq!(read("notes").unwrap_err(), "No memory named notes exists in project memory, which is empty");
        assert!(!tree.root.join("workspace").exists(), "reading makes nothing");
        for name in ["style", "build"] {
            create_document(roots.project().unwrap(), name, "body", "about it").unwrap();
        }
        assert_eq!(read("notes").unwrap_err(), "No memory named notes exists in project memory; there are: build, style");
        let missing_edit = execute_tool(
            &roots,
            "edit_project_memory",
            &input(&[("name", "notes"), ("old_text", "a"), ("new_text", "b"), ("description", "d")]),
            &profile,
        )
        .unwrap_err();
        assert!(missing_edit.ends_with("there are: build, style"), "{missing_edit}");
    }

    /// Every workspace keeps its own project memory: the memory block lists
    /// each workspace's under its own heading, and the tools act on the
    /// memory of the workspace they name — workspace 1's when they name none.
    #[test]
    fn each_workspace_keeps_its_own_project_memory() {
        let tree = TempTree::new("workspaces");
        let first = project_root(Some(&tree.root.join("first"))).unwrap();
        let second = project_root(Some(&tree.root.join("second"))).unwrap();
        let roots = MemoryRoots {
            global: None,
            projects: vec![
                ProjectMemory { workspace: 1, path: "/work/first".into(), root: first.clone() },
                ProjectMemory { workspace: 2, path: "/work/second".into(), root: second.clone() },
            ],
            access: MemoryTierAccess::ALL,
        };
        let profile = PromptProfile::builtin();
        let create = |input: serde_json::Value| {
            execute_tool(&roots, "create_project_memory", input.as_object().unwrap(), &profile)
        };
        create(serde_json::json!({"name": "a", "content": "first body", "description": "first entry"})).unwrap();
        create(serde_json::json!({"name": "b", "content": "second body", "description": "second entry", "workspace": 2})).unwrap();
        assert_eq!(read_document(&first, "a").unwrap().content, "first body");
        assert_eq!(read_document(&second, "b").unwrap().content, "second body");
        assert!(read_document(&first, "b").is_err());
        let error = create(serde_json::json!({"name": "c", "content": "x", "description": "x", "workspace": 3})).unwrap_err();
        assert!(error.contains("workspace 3"), "{error}");

        let context = roots.render_context(&profile).unwrap();
        assert!(context.contains("Project memory of workspace 1 (/work/first)"), "{context}");
        assert!(context.contains("Project memory of workspace 2 (/work/second)"), "{context}");
        assert!(context.contains("first entry") && context.contains("second entry"), "{context}");
        let read = serde_json::json!({"name": "b", "workspace": 2});
        assert_eq!(
            execute_tool(&roots, "read_project_memory", read.as_object().unwrap(), &profile).unwrap(),
            "second body"
        );
    }
}
