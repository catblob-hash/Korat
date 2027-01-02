//! The backend's home on a machine and the commands that let a front end use the machine knowing only how to log in:
//!
//!   $KORAT_HOME (default ~/.korat; a program under backends/ or versions/ of a home takes that one)
//!     backends/<name>/               the backend of instance <name>, its own: the trunk (korat-serve, korat-engine,
//!                                    lib/, data/ with the tokenizers, manifest.json) and its kernel library (modules/<id>/:
//!                                    module.json, lib/ with libkorat-gpu.so and the GPU runtime it was built against);
//!                                    the front end puts a fresh one there from the release index for each GPU instance it
//!                                    makes (and again for another version), `rm` deletes it with the instance
//!     instances/<name>.toml          instances made by `korat-serve new` (a studio port, nothing served)
//!     instances/<name>.module        the kernel library that instance runs on (absent: the one the machine's GPU picks)
//!     logs/<name>.log, <name>.pid    instances started by `korat-serve start`
//!     plugins/<name>/                that instance's plugins, a .wasm file each (plugins.rs)
//!     models/                        the model directory of an instance not given any (files in any folders under it:
//!                                    each is told apart by its header, see models.rs)
//!     current, versions/<v>/,        homes of before API 4: versions side by side that instances were pinned to; still
//!     instances/<name>.version       run for the instances pinned there, deleted by `gc` once nothing uses them
//!
//! Nothing outside it is written (deleting it uninstalls), except the admin sockets in $XDG_RUNTIME_DIR/korat. The
//! instance files of scripts/install.sh (~/.config/korat/serve) and instances running from anywhere are found too.
//! An instance reads the model directories it was made with (`new --model-dir`, any number; none: models/ here); which
//! models it has loaded is up to its queue at run time (queue.rs), nothing here.
//!
//! On Windows the home is %USERPROFILE%\.korat, `current` is a text file holding the path of the folder it points at
//! (symlinks need a privilege there), the programs are korat-serve.exe / korat-engine.exe, a module's library is
//! lib\korat-gpu.dll, the admin sockets are named pipes (\\.\pipe\korat-<name>), `start` detaches with process
//! creation flags instead of setsid, `stop` asks through the admin pipe (POST /shutdown) instead of SIGTERM, and the
//! GPUs come from the display adapters' PCI ids (`gfx_of_pci_id`).
//!
//! Every instance runs its own backend and nothing else: no two share a program, a new instance never takes another's,
//! and another version for an instance is a new backend put in place of its own (`use` then restarts it on that).
//!
//!   korat-serve ls                       JSON: instances (running or not, their backend's version and modules, studio
//!                                        port), the machine's GPUs
//!   korat-serve new <name> [--module ID] [--port N] [--model-dir DIR]...
//!   korat-serve models [<name> | --model-dir DIR ...]
//!   korat-serve start | stop | rm | log <name | instance.toml>      (stop --all; rm deletes its backend too)
//!   korat-serve use <name | instance.toml> [--module ID | auto] [--restart]
//!   korat-serve gc                       delete what nothing uses: backends of no instance, old versions, leftovers
//!
//! A backend is a trunk and a kernel library. The trunk is host code only (the data path, models, pipelines, formats) and
//! the same for every GPU: one per OS. A module is everything built for one GPU family (kernels, launch plans, the
//! device branches) with the GPU runtime it needs bundled, so a machine needs nothing installed but its GPU driver. The
//! front end installs the module for the machine's GPU (or the one picked); an engine loads the one its instance names
//! (`--module`, kept in a file of its own beside the instance file), else the one for the GPU it runs on
//! (`engine_module`).
//!   korat-serve link [dir]               point $KORAT_HOME/current at this build
//!   korat-serve version

use crate::instance::{self, Instance};
#[cfg(test)]
use crate::models;
use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// What a front end checks before it uses `ls` / `start` / ...: bumped when their output or meaning changes.
/// 2: versions side by side, deployments pinned to one (`use`, `new --version`, `gc`, `versions` in `ls`).
/// 3: instances (instances/, `rm`, a studio port each, `instances` in `ls`); versions as a trunk with kernel libraries
///    (modules/<id>/, `modules` of a version and the machine's GPUs in `ls`); no deployments: the model folder
///    (models/ + extra_model_paths.yaml) and one ordered queue for both request layers (/studio/switch, /studio/queue).
/// 4: a backend of its own for every instance (backends/<name>/, run as the instance's program, deleted by `rm`);
///    `new` without --version, `use` without a version; model directories per instance (`new --model-dir`).
/// 5: (1.0.0) the app's canvas runs its workflows over the studio interface node by node (/studio/prompt). (A build
///    before 1.0.0 also served a ComfyUI front end and API there; taken out again.)
/// 6: the front end's nodes come from here (/studio/nodes; docs/node-protocol.md), /studio/prompt takes them; `args`, `start` with options.
/// 7: a model's settings are the startup options of its loader, a language model has a loader of its own, a service is told in one line (`args`): workflows are turned into that by the app, from 1.1.0 on.
pub const API: u32 = crate::bare::API;
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// The user's home folder: $HOME (Windows: %USERPROFILE%).
#[cfg(unix)]
pub fn user_home() -> PathBuf {
    PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| "/root".into()))
}

/// The user's home folder: $HOME (Windows: %USERPROFILE%).
#[cfg(windows)]
pub fn user_home() -> PathBuf {
    let var = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty());
    var("USERPROFILE")
        .map(PathBuf::from)
        .or_else(|| Some(PathBuf::from(var("HOMEDRIVE")?).join(var("HOMEPATH")?)))
        .unwrap_or_else(|| PathBuf::from(r"C:\Users\Default"))
}

/// A program's file name here ("korat-serve", Windows "korat-serve.exe").
pub fn exe_name(stem: &str) -> String {
    format!("{stem}{}", std::env::consts::EXE_SUFFIX)
}

/// The kernel library's library, in its lib/ (or beside the engine of a source build).
#[cfg(unix)]
const GPU_LIB: &str = "libkorat-gpu.so";
#[cfg(windows)]
const GPU_LIB: &str = "korat-gpu.dll";

/// std::fs::canonicalize; on Windows without the \\?\ prefix it puts on every path when the path is a usual one
/// (shorter than MAX_PATH): paths shown, compared with the ones processes report and given to programs stay as people
/// and programs write them.
pub fn canonical(p: &Path) -> std::io::Result<PathBuf> {
    let c = std::fs::canonicalize(p)?;
    #[cfg(windows)]
    if let Some(s) = c.to_str().and_then(strip_verbatim) {
        return Ok(PathBuf::from(s));
    }
    Ok(c)
}

/// "\\?\C:\x" -> "C:\x", "\\?\UNC\server\share" -> "\\server\share" (None: no such prefix, or a path too long to go
/// without it).
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
fn strip_verbatim(s: &str) -> Option<String> {
    if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
        return (rest.len() + 2 < 260).then(|| format!(r"\\{rest}"));
    }
    let rest = s.strip_prefix(r"\\?\")?;
    let b = rest.as_bytes();
    (b.len() >= 3 && b[0].is_ascii_alphabetic() && b[1] == b':' && b[2] == b'\\' && rest.len() < 260).then(|| rest.to_owned())
}

pub fn home() -> PathBuf {
    match std::env::var("KORAT_HOME") {
        Ok(h) if !h.trim().is_empty() => PathBuf::from(h.trim()),
        _ => exe_dir().and_then(|d| home_of_program(&d)).unwrap_or_else(|| user_home().join(".korat")),
    }
}

/// The home a program folder is in: `<home>/backends/<name>` or `<home>/versions/<v>` (None: elsewhere, a source build).
fn home_of_program(dir: &Path) -> Option<PathBuf> {
    let parent = dir.parent()?;
    let kind = parent.file_name()?;
    (kind == "backends" || kind == "versions").then(|| parent.parent().map(Path::to_path_buf)).flatten()
}

/// The folder of this program (symlinks resolved: `current/korat-serve` is the version's or the build's).
pub fn exe_dir() -> Option<PathBuf> {
    std::env::current_exe().ok().and_then(|e| canonical(&e).ok()).and_then(|e| e.parent().map(Path::to_path_buf))
}

/// The AMD GPUs of this machine as gfx targets ("gfx1201"), as the kernel driver lists them.
#[cfg(unix)]
pub fn machine_gfx() -> Vec<String> {
    let mut out = Vec::new();
    let Ok(rd) = std::fs::read_dir("/sys/class/kfd/kfd/topology/nodes") else { return out };
    let mut nodes: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    nodes.sort();
    for n in nodes {
        let Ok(t) = std::fs::read_to_string(n.join("properties")) else { continue };
        let v = t.lines().find_map(|l| l.strip_prefix("gfx_target_version ")).and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0);
        if v != 0 {
            out.push(format!("gfx{}{}{:x}", v / 10000, (v / 100) % 100, v % 100));
        }
    }
    out
}

/// The NVIDIA GPUs of this machine (their model names), as the driver lists them.
#[cfg(unix)]
pub fn machine_nvidia() -> Vec<String> {
    let Ok(rd) = std::fs::read_dir("/proc/driver/nvidia/gpus") else { return Vec::new() };
    let mut gpus: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    gpus.sort();
    gpus.iter()
        .map(|g| {
            let t = std::fs::read_to_string(g.join("information")).unwrap_or_default();
            t.lines().find_map(|l| l.strip_prefix("Model:")).map(|m| m.trim().to_owned()).unwrap_or_else(|| "NVIDIA GPU".into())
        })
        .collect()
}

/// The targets of this machine's NVIDIA GPUs that there is a module for ("sm_120"), by their PCI ids.
#[cfg(unix)]
pub fn machine_sm() -> Vec<String> {
    let Ok(rd) = std::fs::read_dir("/proc/driver/nvidia/gpus") else { return Vec::new() };
    let mut at: Vec<_> = rd.flatten().map(|e| e.file_name()).collect();
    at.sort();
    at.iter()
        .filter_map(|a| std::fs::read_to_string(Path::new("/sys/bus/pci/devices").join(a).join("device")).ok())
        .filter_map(|t| sm_of_pci(u16::from_str_radix(t.trim().trim_start_matches("0x"), 16).ok()?))
        .map(str::to_owned)
        .collect()
}

/// The target of an NVIDIA card by its PCI device id, for the chips there is a module for (the app's machine.rs has the same):
/// GB202, GB203, GB206, GB207, GB205.
fn sm_of_pci(id: u16) -> Option<&'static str> {
    matches!(id, 0x2b80..=0x2dff | 0x2f00..=0x2fff).then_some("sm_120")
}

/// AMD GPUs on Windows by PCI device id (the kernel driver names the gfx target on Linux; the Windows driver names
/// only the product): the one table to extend when a module is built for another GPU. An AMD id not in it gives no
/// target, and pick_module then falls back as it does for a machine without AMD GPUs.
const AMD_GFX: &[(u16, &str)] = &[
    // Navi 48: RX 9070 XT / 9070 / 9070 GRE / AI PRO R9700
    (0x7550, "gfx1201"),
    (0x7551, "gfx1201"),
    // Navi 44: RX 9060 XT / 9060
    (0x7590, "gfx1200"),
    (0x7591, "gfx1200"),
];

/// (vendor, device) of a PCI hardware id ("PCI\VEN_1002&DEV_7550&SUBSYS_...&REV_C0", any case).
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
fn pci_ids(hardware_id: &str) -> Option<(u16, u16)> {
    let id = hardware_id.to_ascii_uppercase();
    let rest = id.strip_prefix("PCI\\")?;
    let field = |key: &str| -> Option<u16> {
        let at = rest.find(key)? + key.len();
        u16::from_str_radix(rest.get(at..at + 4)?, 16).ok()
    };
    Some((field("VEN_")?, field("DEV_")?))
}

/// The gfx target of an AMD GPU by its PCI hardware id (None: not AMD, or not in AMD_GFX).
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
fn gfx_of_pci_id(hardware_id: &str) -> Option<&'static str> {
    match pci_ids(hardware_id)? {
        (0x1002, dev) => AMD_GFX.iter().find(|(d, _)| *d == dev).map(|(_, g)| *g),
        _ => None,
    }
}

/// The AMD GPUs of this machine as gfx targets ("gfx1201"), from the display adapters present (see AMD_GFX).
#[cfg(windows)]
pub fn machine_gfx() -> Vec<String> {
    crate::win::display_adapters().iter().filter_map(|a| gfx_of_pci_id(&a.hardware_id)).map(str::to_owned).collect()
}

/// The NVIDIA GPUs of this machine (their model names), from the display adapters present.
#[cfg(windows)]
pub fn machine_nvidia() -> Vec<String> {
    crate::win::display_adapters()
        .into_iter()
        .filter(|a| pci_ids(&a.hardware_id).is_some_and(|(ven, _)| ven == 0x10de))
        .map(|a| if a.desc.trim().is_empty() { "NVIDIA GPU".to_owned() } else { a.desc.trim().to_owned() })
        .collect()
}

#[cfg(windows)]
pub fn machine_sm() -> Vec<String> {
    crate::win::display_adapters().iter().filter_map(|a| pci_ids(&a.hardware_id)).filter(|(ven, _)| *ven == 0x10de).filter_map(|(_, dev)| sm_of_pci(dev)).map(str::to_owned).collect()
}

/// The targets of all this machine's GPUs ("gfx1201", "sm_120").
fn machine_targets() -> Vec<String> {
    let mut t = machine_gfx();
    t.extend(machine_sm());
    t
}

/// Resolve executable and data paths within the selected service package.
pub fn default_engine() -> PathBuf {
    default_program("korat-engine")
}

pub fn default_program(stem: &str) -> PathBuf {
    exe_dir().unwrap_or_else(home).join(exe_name(stem))
}

pub fn default_data_dir() -> PathBuf {
    exe_dir().unwrap_or_else(home).join("data")
}

// ------------------------------------------------------------------ versions

fn versions_dir() -> PathBuf {
    home().join("versions")
}

/// Versions as numbers, for ordering ("0.10.0" after "0.9.3").
pub fn version_key(v: &str) -> Vec<u64> {
    v.split(['.', '-', '+']).map(|p| p.parse().unwrap_or(0)).collect()
}

fn valid_version(v: &str) -> bool {
    !v.is_empty() && v.len() <= 32 && !v.starts_with('.') && v.chars().all(|c| c.is_ascii_alphanumeric() || ".-+".contains(c))
}

/// The versions installed in this home, oldest first.
pub fn installed() -> Vec<String> {
    let mut out: Vec<String> = std::fs::read_dir(versions_dir())
        .map(|rd| {
            rd.flatten()
                .filter_map(|e| {
                    let n = e.file_name().to_string_lossy().into_owned();
                    (valid_version(&n) && e.path().join(exe_name("korat-serve")).is_file()).then_some(n)
                })
                .collect()
        })
        .unwrap_or_default();
    out.sort_by_key(|v| version_key(v));
    out
}

/// The installed version a folder is (`versions/<v>` of this home), None for anything else (a source build).
fn version_of_dir(dir: &Path) -> Option<String> {
    let vd = canonical(&versions_dir()).ok()?;
    let d = canonical(dir).ok()?;
    (d.parent()? == vd).then(|| d.file_name().map(|n| n.to_string_lossy().into_owned())).flatten().filter(|v| valid_version(v))
}

/// The version `current` points at (None: nothing installed, or a source build is linked).
#[cfg(unix)]
fn current_version() -> Option<String> {
    version_of_dir(&home().join("current"))
}

/// The version `current` points at (None: nothing installed, or a source build is linked).
#[cfg(windows)]
fn current_version() -> Option<String> {
    current_link().and_then(|d| version_of_dir(&d))
}

/// The installed version this program is.
fn own_version() -> Option<String> {
    exe_dir().and_then(|d| version_of_dir(&d))
}

/// The file that says which version an instance file runs.
fn pin_file(config: &Path) -> PathBuf {
    config.with_extension("version")
}

pub fn pinned(config: &Path) -> Option<String> {
    std::fs::read_to_string(pin_file(config)).ok().map(|t| t.trim().to_owned()).filter(|t| valid_version(t))
}

fn set_pin(config: &Path, version: Option<&str>) -> Result<()> {
    let f = pin_file(config);
    match version {
        Some(v) => {
            let tmp = f.with_extension("version.tmp");
            std::fs::write(&tmp, format!("{v}\n"))?;
            std::fs::rename(&tmp, &f)?;
        }
        None => {
            if f.exists() {
                std::fs::remove_file(&f)?;
            }
        }
    }
    Ok(())
}

/// The file that says which kernel library an instance runs on (none: the one the machine's GPU picks).
fn module_file(config: &Path) -> PathBuf {
    config.with_extension("module")
}

/// The kernel library an instance named (None: the one the machine's GPU picks).
pub fn chosen_module(config: &Path) -> Option<String> {
    std::fs::read_to_string(module_file(config)).ok().map(|t| t.trim().to_owned()).filter(|t| valid_version(t))
}

fn set_module(config: &Path, id: Option<&str>) -> Result<()> {
    let f = module_file(config);
    match id {
        Some(m) => {
            let tmp = f.with_extension("module.tmp");
            std::fs::write(&tmp, format!("{m}\n"))?;
            std::fs::rename(&tmp, &f)?;
        }
        None => {
            if f.exists() {
                std::fs::remove_file(&f)?;
            }
        }
    }
    Ok(())
}

/// The module the program running an instance was started on (`start` hands the instance's choice on in KORAT_MODULE).
pub fn wanted_module() -> Option<String> {
    std::env::var("KORAT_MODULE").ok().map(|m| m.trim().to_owned()).filter(|m| valid_version(m))
}

/// The version an instance that is not running would start with: its own backend's, else (a home of before API 4)
/// the one it is pinned to, else `current`'s.
fn would_run(config: &Path) -> Option<String> {
    if let Some(d) = backend_of(config) {
        return Some(version_in(Some(&d)));
    }
    pinned(config).or_else(current_version).or_else(|| (current_link().is_some()).then(|| VERSION.to_owned()))
}

/// The installed versions running programs use: (version, pid).
fn versions_in_use() -> Vec<(String, u32)> {
    programs_in_use(&versions_dir())
}

/// The program folders under `base` (backends/, versions/) running programs use: (folder name, pid) from /proc.
#[cfg(unix)]
fn programs_in_use(base: &Path) -> Vec<(String, u32)> {
    let Ok(vd) = std::fs::canonicalize(base) else { return Vec::new() };
    let mut out = Vec::new();
    let Ok(rd) = std::fs::read_dir("/proc") else { return out };
    for e in rd.flatten() {
        let Ok(pid) = e.file_name().to_string_lossy().parse::<u32>() else { continue };
        let Ok(exe) = std::fs::read_link(e.path().join("exe")) else { continue };
        if let Ok(rest) = exe.strip_prefix(&vd) {
            if let Some(first) = rest.components().next() {
                out.push((first.as_os_str().to_string_lossy().into_owned(), pid));
            }
        }
    }
    out
}

/// The program folders under `base` (backends/, versions/) running programs use: (folder name, pid), from the program
/// file of every process.
#[cfg(windows)]
fn programs_in_use(base: &Path) -> Vec<(String, u32)> {
    // (paths compared as Windows does, without regard to case)
    let mut bases: Vec<String> = Vec::new();
    for d in [canonical(base).ok(), Some(base.to_path_buf())].into_iter().flatten() {
        let mut b = d.to_string_lossy().into_owned();
        if !b.ends_with('\\') {
            b.push('\\');
        }
        if !bases.contains(&b) {
            bases.push(b);
        }
    }
    let mut out = Vec::new();
    for (pid, exe) in crate::win::processes() {
        let e = exe.to_string_lossy();
        let e = strip_verbatim(&e).unwrap_or_else(|| e.into_owned());
        for b in &bases {
            if e.len() > b.len() && e.as_bytes()[..b.len()].eq_ignore_ascii_case(b.as_bytes()) {
                if let Some(first) = e[b.len()..].split(['\\', '/']).next().filter(|f| !f.is_empty()) {
                    out.push((first.to_owned(), pid));
                }
                break;
            }
        }
    }
    out
}

// ------------------------------------------------------------------ kernel libraries

/// A program folder: the one given, else this program's own.
fn program_dir(dir: Option<&Path>) -> Option<PathBuf> {
    match dir {
        Some(d) => Some(d.to_path_buf()),
        None => exe_dir(),
    }
}

/// A program folder's manifest.json (this program's own when None).
fn manifest_of(dir: Option<&Path>) -> Value {
    program_dir(dir).and_then(|d| std::fs::read_to_string(d.join("manifest.json")).ok()).and_then(|t| serde_json::from_str::<Value>(&t).ok()).unwrap_or(Value::Null)
}

/// The version a program folder holds (this program's own when None): its manifest's, else (a source build, or a
/// version of before manifests) the folder's name under versions/, else this program's.
fn version_in(dir: Option<&Path>) -> String {
    manifest_of(dir)["version"].as_str().map(str::to_owned).or_else(|| dir.and_then(version_of_dir)).unwrap_or_else(|| VERSION.to_owned())
}

/// Whether a program folder is a trunk that runs on kernel libraries (from 0.5.0; before, the engine carried its kernels).
fn uses_modules(dir: Option<&Path>) -> bool {
    manifest_of(dir)["gpu_modules"] == true
}

/// The kernel libraries installed in a version folder: (id, its module.json), by id.
pub fn installed_modules(version_dir: &Path) -> Vec<(String, Value)> {
    let mut out: Vec<(String, Value)> = std::fs::read_dir(version_dir.join("modules"))
        .map(|rd| {
            rd.flatten()
                .filter_map(|e| {
                    let id = e.file_name().to_string_lossy().into_owned();
                    if !valid_version(&id) || !e.path().join("lib").join(GPU_LIB).is_file() {
                        return None;
                    }
                    let about = std::fs::read_to_string(e.path().join("module.json")).ok().and_then(|t| serde_json::from_str::<Value>(&t).ok()).unwrap_or_else(|| json!({}));
                    Some((id, about))
                })
                .collect()
        })
        .unwrap_or_default();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

/// The module among `mods` for a machine with GPUs of these targets ("gfx1201", "sm_120"; `nvidia`: it has NVIDIA ones, known
/// or not): an AMD one listing one of them, then an AMD one for every AMD GPU (no list), then an NVIDIA one in the same way.
/// The front end recommends modules by the same rule.
pub fn pick_module<'a>(mods: &'a [(String, Value)], gfx: &[String], nvidia: bool) -> Option<&'a (String, Value)> {
    let amd = gfx.iter().any(|g| g.starts_with("gfx"));
    let lists = |m: &&(String, Value)| m.1["gfx"].as_array().is_some_and(|a| a.iter().filter_map(Value::as_str).any(|g| gfx.iter().any(|x| x == g)));
    let any_gfx = |m: &&(String, Value)| m.1["gfx"].as_array().is_none_or(|a| a.is_empty());
    let of = |vendor: &'static str, here: bool| {
        let all = move || mods.iter().filter(move |m| here && m.1["vendor"].as_str() == Some(vendor));
        all().find(lists).or_else(|| all().find(any_gfx))
    };
    of("amd", amd).or_else(|| of("nvidia", nvidia))
}

fn gpus_in_words() -> String {
    let mut g = machine_gfx();
    g.extend(machine_nvidia());
    if g.is_empty() { "no GPU found".into() } else { g.join(", ") }
}

/// The kernel library the engine of a program folder (this program's own when None) runs on here: (id, its lib/); `want`,
/// the one the instance named, else the one this machine's GPUs pick. None when the engine needs none: the instance
/// file names its engine, the engine has its module beside it (a source build) or carries its kernels (versions before
/// 0.5.0). An error when the backend has no module for this machine's GPUs, or not the one named.
pub fn engine_module(dir: Option<&Path>, named_engine: bool, want: Option<&str>) -> Result<Option<(String, PathBuf)>> {
    if named_engine || !uses_modules(dir) {
        return Ok(None);
    }
    let version = version_in(dir);
    let Some(dir) = program_dir(dir) else { return Ok(None) };
    if dir.join(GPU_LIB).is_file() {
        return Ok(None);
    }
    let mods = installed_modules(&dir);
    if let Some(w) = want {
        if mods.iter().any(|(id, _)| id == w) {
            return Ok(Some((w.to_owned(), dir.join("modules").join(w).join("lib"))));
        }
        let have: Vec<&str> = mods.iter().map(|m| m.0.as_str()).collect();
        bail!("backend {version} has no kernel library {w} (installed: {}): the front end installs it with the backend", if have.is_empty() { "none".into() } else { have.join(", ") });
    }
    match pick_module(&mods, &machine_targets(), !machine_nvidia().is_empty()) {
        Some((id, _)) => Ok(Some((id.clone(), dir.join("modules").join(id).join("lib")))),
        None => {
            let have: Vec<&str> = mods.iter().map(|m| m.0.as_str()).collect();
            bail!(
                "backend {version} has no kernel library for this machine's GPUs ({}; installed: {}): the front end installs it with the backend",
                gpus_in_words(),
                if have.is_empty() { "none".into() } else { have.join(", ") }
            )
        }
    }
}

/// A program folder's installed modules (this program's own when None), for `ls` / `version`: what each is for and
/// carries.
fn modules_json(dir: Option<&Path>) -> Value {
    let mods = program_dir(dir).map(|d| installed_modules(&d)).unwrap_or_default();
    Value::Array(
        mods.into_iter()
            .map(|(id, m)| json!({"id": id, "vendor": m["vendor"], "gfx": m["gfx"], "device": m["device"], "label": m["label"], "kernels": m["kernels"], "korat": m["korat"], "runtime": m["runtime"].as_str().unwrap_or(""), "about": m["about"]}))
            .collect(),
    )
}

// ------------------------------------------------------------------ the backends of instances

fn backends_dir() -> PathBuf {
    home().join("backends")
}

/// The backend instance `name` has of its own in this home, when it has one.
fn own_backend(name: &str) -> Option<PathBuf> {
    let d = backends_dir().join(name);
    (valid_name(name) && d.join(exe_name("korat-serve")).is_file()).then_some(d)
}

/// The backend of its own the instance of an instance file runs (one of this home's instance files only).
fn backend_of(config: &Path) -> Option<PathBuf> {
    let name = config.file_stem()?.to_str()?;
    config.parent().is_some_and(|p| same_file(p, &instances_dir())).then(|| own_backend(name)).flatten()
}

/// The program folder an instance file's instance runs from: its own backend, else (a home of before API 4) the
/// version it is pinned to; None: the program that starts it.
fn runs_from(config: &Path) -> Option<PathBuf> {
    backend_of(config).or_else(|| pinned(config).map(|v| versions_dir().join(v)).filter(|d| d.join(exe_name("korat-serve")).is_file()))
}

/// A folder of backends/ going: renamed out of the way first (the name is free again at once, and a program running
/// from it keeps its files), then deleted; what could not be deleted (Windows: a program runs from it) the front end takes
/// when the program is gone, or `gc` later.
fn remove_program_dir(dir: &Path, name: &str) -> Result<()> {
    let old = backends_dir().join(format!(".old.{name}.{}", std::process::id()));
    std::fs::rename(dir, &old).with_context(|| format!("moving {} aside", dir.display()))?;
    let _ = std::fs::remove_dir_all(&old);
    // (this very program lies in it: all but its own file goes)
    if cfg!(windows) && old.exists() && exe_dir().and_then(|d| canonical(&old).ok().map(|o| o == d)).unwrap_or(false) {
        for e in std::fs::read_dir(&old).into_iter().flatten().flatten() {
            let _ = if e.path().is_dir() { std::fs::remove_dir_all(e.path()) } else { std::fs::remove_file(e.path()) };
        }
    }
    Ok(())
}

/// The program file a process runs now (where it is now, when its folder was renamed since it started).
#[cfg(unix)]
fn exe_of_pid(pid: u32) -> Option<PathBuf> {
    std::fs::read_link(format!("/proc/{pid}/exe")).ok()
}

#[cfg(windows)]
fn exe_of_pid(pid: u32) -> Option<PathBuf> {
    crate::win::image_path(pid)
}

// ------------------------------------------------------------------ instances on this machine

fn instances_dir() -> PathBuf {
    home().join("instances")
}

/// Folders instance files are kept in: this home's, then scripts/install.sh's.
fn config_dirs() -> Vec<PathBuf> {
    migrate();
    vec![instances_dir(), user_home().join(".config").join("korat").join("serve")]
}

/// The home of an earlier version kept its front end's backends as deployments (deploy/<name>.toml, each with a
/// model set): they become instances that keep their port for the studio interface (their model sets are dropped:
/// models are switched at run time).
fn migrate() {
    let old = home().join("deploy");
    if !old.is_dir() || instances_dir().exists() {
        return;
    }
    if std::fs::rename(&old, instances_dir()).is_err() {
        return;
    }
    let Ok(rd) = std::fs::read_dir(instances_dir()) else { return };
    for e in rd.flatten() {
        let p = e.path();
        if p.extension().is_none_or(|x| x != "toml") {
            continue;
        }
        let Ok(mut d) = Instance::load(&p) else { continue };
        let loopback = d.listen.parse::<std::net::SocketAddr>().is_ok_and(|a| a.ip().is_loopback());
        if !d.studio.is_empty() || !loopback {
            continue;
        }
        d.studio = std::mem::take(&mut d.listen);
        let _ = d.save(&p);
    }
}

fn config_files() -> Vec<PathBuf> {
    let mut out = Vec::new();
    for d in config_dirs() {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        let mut files: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "toml")).collect();
        files.sort();
        out.extend(files);
    }
    out
}

fn valid_name(name: &str) -> bool {
    !name.is_empty() && name.len() <= 64 && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

/// The folder of an instance's plugins: its own, whatever runs beside it.
pub fn plugins_of(i: &Instance) -> PathBuf {
    let named = i.options.plugins_dir.clone();
    // (its name comes from a file: one that could lead elsewhere has none)
    named.unwrap_or_else(|| home().join("plugins").join(if valid_name(&i.name) { &i.name } else { "-" }))
}

/// An instance named on the command line: a file path, or the name of one in the instance folders, or a running
/// one's file.
pub async fn find_config(target: &str) -> Result<PathBuf> {
    let p = PathBuf::from(target);
    if target.contains('/') || (cfg!(windows) && target.contains('\\')) || target.ends_with(".toml") {
        let home_rel = target.strip_prefix("~/").or_else(|| if cfg!(windows) { target.strip_prefix("~\\") } else { None });
        let p = if let Some(rest) = home_rel { user_home().join(rest) } else { p };
        if p.is_file() {
            return Ok(p);
        }
        bail!("no instance file {}", p.display());
    }
    for f in config_files() {
        if f.file_stem().is_some_and(|s| s == target) {
            return Ok(f);
        }
    }
    for r in running().await {
        if r.name == target {
            if let Some(c) = r.config {
                return Ok(c);
            }
        }
    }
    bail!("no instance called {target} (instance files are in {})", config_dirs().iter().map(|d| d.display().to_string()).collect::<Vec<_>>().join(", "))
}

pub struct Running {
    pub no_engine: bool,
    pub name: String,
    pub socket: PathBuf,
    pub config: Option<PathBuf>,
    pub listen: String,
    pub studio: String,
    pub pid: Option<u32>,
    /// the version of the program running it (empty: one older than this answer)
    pub version: String,
    /// the kernel library its engine runs on (null: none needed, or an older backend)
    pub module: Value,
}

async fn ask(sock: &Path) -> Option<Value> {
    match tokio::time::timeout(Duration::from_secs(3), crate::admin::request(sock, "GET", "/instance", None)).await {
        Ok(Ok((200, v))) => Some(v),
        // (a backend of an earlier version: its settings were a deployment)
        _ => match tokio::time::timeout(Duration::from_secs(3), crate::admin::request(sock, "GET", "/deployment", None)).await {
            Ok(Ok((200, mut v))) => {
                v["instance"] = v["deployment"].clone();
                Some(v)
            }
            _ => None,
        },
    }
}

/// The admin sockets in the default socket folder.
#[cfg(unix)]
fn default_sockets() -> Vec<PathBuf> {
    let mut socks: Vec<PathBuf> = Vec::new();
    if let Some(dir) = instance::default_socket("x").parent() {
        if let Ok(rd) = std::fs::read_dir(dir) {
            for e in rd.flatten() {
                if e.path().extension().is_some_and(|x| x == "sock") {
                    socks.push(e.path());
                }
            }
        }
    }
    socks
}

/// The admin pipes with the default names (\\.\pipe\korat-*).
#[cfg(windows)]
fn default_sockets() -> Vec<PathBuf> {
    let Ok(rd) = std::fs::read_dir(instance::PIPE_DIR) else { return Vec::new() };
    rd.flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with(instance::PIPE_PREFIX))
        .map(|n| PathBuf::from(format!("{}{n}", instance::PIPE_DIR)))
        .collect()
}

/// Every instance whose admin socket answers: the default socket folder's, and those the instance files name.
pub async fn running() -> Vec<Running> {
    let mut socks: Vec<PathBuf> = default_sockets();
    for f in config_files() {
        if let Ok(d) = Instance::load(&f) {
            socks.push(d.admin_socket());
        }
    }
    socks.sort();
    socks.dedup();
    let mut out = Vec::new();
    for s in socks {
        let Some(v) = ask(&s).await else { continue };
        let inst = &v["instance"];
        out.push(Running {
            no_engine: inst["no_engine"] == true,
            name: inst["name"].as_str().unwrap_or("").to_owned(),
            socket: s,
            config: v["config_path"].as_str().map(PathBuf::from),
            listen: inst["listen"].as_str().unwrap_or("").to_owned(),
            studio: inst["studio"].as_str().unwrap_or("").to_owned(),
            pid: v["pid"].as_u64().map(|p| p as u32),
            // (the installed version it runs from, else what the program says it is: a source build)
            version: v["exe"].as_str().and_then(|e| Path::new(e).parent().and_then(version_of_dir)).or_else(|| v["version"].as_str().map(str::to_owned)).unwrap_or_default(),
            module: v["module"].clone(),
        });
    }
    out
}

fn port_of(listen: &str) -> Option<u16> {
    listen.rsplit(':').next().and_then(|p| p.parse().ok())
}

fn same_file(a: &Path, b: &Path) -> bool {
    match (canonical(a), canonical(b)) {
        (Ok(x), Ok(y)) => x == y,
        _ => a == b,
    }
}

/// The systemd user unit scripts/install.sh made for an instance file, when there is one.
#[cfg(unix)]
fn unit_for(config: &Path) -> Option<String> {
    let units = user_home().join(".config/systemd/user/korat-serve@.service");
    let dir = user_home().join(".config/korat/serve");
    if units.is_file() && config.parent().is_some_and(|p| same_file(p, &dir)) {
        let stem = config.file_stem()?.to_string_lossy().into_owned();
        return Some(format!("korat-serve@{stem}.service"));
    }
    None
}

/// (no systemd on Windows)
#[cfg(windows)]
fn unit_for(_config: &Path) -> Option<String> {
    None
}

fn systemctl(args: &[&str]) -> Result<(bool, String)> {
    let o = std::process::Command::new("systemctl").arg("--user").args(args).output().context("systemctl")?;
    Ok((o.status.success(), format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr))))
}

fn unit_active(unit: &str) -> bool {
    cfg!(unix) && systemctl(&["is-active", "--quiet", unit]).map(|(ok, _)| ok).unwrap_or(false)
}

fn log_file(name: &str) -> PathBuf {
    home().join("logs").join(format!("{name}.log"))
}

fn pid_file(name: &str) -> PathBuf {
    home().join("logs").join(format!("{name}.pid"))
}

#[cfg(unix)]
fn alive(pid: u32) -> bool {
    // SAFETY: kill(2) with signal 0 only checks the process exists.
    pid > 0 && unsafe { libc::kill(pid as i32, 0) } == 0
}

#[cfg(windows)]
fn alive(pid: u32) -> bool {
    crate::win::alive(pid)
}

/// The process of a pid file is a backend that still runs (Unix: it runs; Windows, where pids come back sooner: it
/// also runs korat-serve.exe).
#[cfg(unix)]
pub(crate) fn backend_alive(pid: u32) -> bool {
    alive(pid)
}

#[cfg(windows)]
pub(crate) fn backend_alive(pid: u32) -> bool {
    alive(pid)
        && crate::win::image_path(pid).is_some_and(|p| p.file_stem().is_some_and(|s| ["korat-serve", "korat-nodes"].iter().any(|name| s.to_string_lossy().eq_ignore_ascii_case(name))))
}

/// A korat-serve process running this instance file (for backends of earlier versions, whose admin socket does not
/// say its pid): from /proc, matched on the program name and the file.
#[cfg(unix)]
fn pid_running(config: &Path) -> Option<u32> {
    let want = std::fs::canonicalize(config).ok();
    for e in std::fs::read_dir("/proc").ok()?.flatten() {
        let Ok(pid) = e.file_name().to_string_lossy().parse::<u32>() else { continue };
        let Ok(cmd) = std::fs::read(e.path().join("cmdline")) else { continue };
        let args: Vec<String> = cmd.split(|b| *b == 0).filter(|a| !a.is_empty()).map(|a| String::from_utf8_lossy(a).into_owned()).collect();
        if args.first().is_none_or(|a| !a.ends_with("korat-serve") && !a.ends_with("korat-nodes")) || args.get(1).is_some_and(|a| a == "start" || a == "ls" || a == "ctl") {
            continue;
        }
        let cwd = std::fs::read_link(e.path().join("cwd")).unwrap_or_default();
        if args[1..].iter().any(|a| {
            let p = if Path::new(a).is_absolute() { PathBuf::from(a) } else { cwd.join(a) };
            std::fs::canonicalize(&p).ok() == want
        }) {
            return Some(pid);
        }
    }
    None
}

/// A korat-serve process running this instance file: on Windows the one `start` wrote the pid file of, while it runs
/// (a backend started otherwise is found by its admin pipe answering).
#[cfg(windows)]
fn pid_running(config: &Path) -> Option<u32> {
    let name = Instance::load(config).ok()?.name;
    std::fs::read_to_string(pid_file(&name)).ok()?.trim().parse().ok().filter(|p| backend_alive(*p))
}

// ------------------------------------------------------------------ model sets (tests)

/// The family order `fill_models` picks the first model in.
#[cfg(test)]
const FAMILY_ORDER: &[&str] = &["moss", "qwen", "krea", "anima", "ideogram", "h3", "ksr", "h3v", "zimage", "ltx25"];

/// Fills a setup into an instance's settings: a DiT (given, or the first complete set the folder holds), its task, text
/// encoder and VAE.
#[cfg(test)]
pub fn fill_models(d: &mut Instance, dit: Option<&str>) -> Result<&'static str> {
    let dirs = d.dirs();
    let complete = |dit: &str, fam: &str| -> Option<instance::ModelSet> {
        let asked = korat_pictures::instance::Setup { task: instance::TaskCfg { kind: String::new(), ..Default::default() }, models: instance::ModelSet { dit: dit.to_owned(), ..Default::default() }, ..Default::default() };
        let all = crate::pictures::with(crate::pictures::Folders::at(&dirs), || korat_pictures::instance::filled(&asked)).ok()?;
        korat_pictures::instance::lacks(&all, fam).is_empty().then_some(all.models)
    };
    let chosen = match dit {
        Some(name) => {
            let p = dirs.resolve("diffusion_models", name).ok_or_else(|| anyhow!("{name} not found in the model folders"))?;
            let fam = models::family("diffusion_models", &p);
            if fam.is_empty() {
                bail!("{name} is not a diffusion model this engine runs");
            }
            let set = complete(name, fam).ok_or_else(|| anyhow!("no text encoder / VAE for {} in the model folders", instance::family_name(fam)))?;
            (set, fam)
        }
        None => {
            let dits: Vec<(String, &'static str)> = dirs
                .list("diffusion_models")
                .into_iter()
                .filter_map(|n| {
                    let f = models::family("diffusion_models", &dirs.resolve("diffusion_models", &n)?);
                    (!f.is_empty()).then_some((n, f))
                })
                .collect();
            let mut found = None;
            'fams: for fam in FAMILY_ORDER {
                for (n, f) in &dits {
                    if f == fam {
                        if let Some(set) = complete(n, f) {
                            found = Some((set, *f));
                            break 'fams;
                        }
                    }
                }
            }
            found.ok_or_else(|| {
                let where_ = dirs.roots.iter().filter(|p| p.is_dir()).map(|p| p.display().to_string()).collect::<Vec<_>>();
                if dits.is_empty() {
                    anyhow!("no diffusion model this engine runs in the model folders ({})", if where_.is_empty() { "none of them exists".into() } else { where_.join(", ") })
                } else {
                    anyhow!("diffusion models found ({}), but no matching text encoder / VAE", dits.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>().join(", "))
                }
            })?
        }
    };
    let (set, fam) = chosen;
    d.models = set;
    d.task.kind = korat_pictures::instance::default_task(fam).to_owned();
    Ok(fam)
}

// ------------------------------------------------------------------ commands

fn out(v: Value) -> Result<()> {
    println!("{}", serde_json::to_string_pretty(&v)?);
    Ok(())
}

#[cfg(unix)]
fn current_link() -> Option<PathBuf> {
    std::fs::read_link(home().join("current")).ok()
}

/// What `current` points at. On Windows a text file with the folder's path (`link` writes it: a symlink needs a
/// privilege there); a symlink or junction made by hand is read too.
#[cfg(windows)]
fn current_link() -> Option<PathBuf> {
    let c = home().join("current");
    std::fs::read_link(&c)
        .ok()
        .or_else(|| std::fs::read_to_string(&c).ok().map(|t| PathBuf::from(t.trim())).filter(|p| !p.as_os_str().is_empty()))
}

/// `ls`
pub async fn ls(_args: &[String]) -> Result<()> {
    let run = running().await;
    let mut insts = Vec::new();
    let mut shown: Vec<PathBuf> = Vec::new();
    for r in &run {
        let unit = r.config.as_deref().and_then(unit_for);
        let how = match &unit {
            Some(u) if unit_active(u) => "systemd",
            _ => "process",
        };
        if let Some(c) = &r.config {
            shown.push(c.clone());
        }
        insts.push(json!({
            "name": r.name, "no_engine": r.no_engine, "config": r.config, "studio": r.studio, "port": port_of(&r.studio), "listen": r.listen,
            "listen_port": port_of(&r.listen), "running": true, "pid": r.pid, "how": how, "unit": unit, "socket": r.socket,
            "version": r.version, "pinned": r.config.as_deref().and_then(pinned),
            "module": r.module, "module_choice": r.config.as_deref().and_then(chosen_module),
            "backend": r.config.as_deref().and_then(backend_of), "modules": r.config.as_deref().and_then(runs_from).map(|d| modules_json(Some(&d))),
            "model_dirs": r.config.as_deref().and_then(|c| Instance::load(c).ok()).map(|d| model_dirs_json(&d)),
        }));
    }
    for f in config_files() {
        if shown.iter().any(|s| same_file(s, &f)) {
            continue;
        }
        let stem = f.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        match Instance::load(&f) {
            Ok(d) => {
                // (a backend of an earlier version on a socket of its own that did not answer above)
                let pid = pid_running(&f);
                insts.push(json!({
                    "name": d.name, "no_engine": d.no_engine, "config": f, "studio": d.studio, "port": port_of(&d.studio), "listen": d.listen,
                    "listen_port": port_of(&d.listen), "running": pid.is_some(),
                    "pid": pid, "how": if pid.is_some() { json!("process") } else { Value::Null }, "unit": unit_for(&f),
                    "version": would_run(&f), "pinned": pinned(&f), "module_choice": chosen_module(&f),
                    "backend": backend_of(&f), "modules": runs_from(&f).map(|d| modules_json(Some(&d))),
                    "model_dirs": model_dirs_json(&d),
                }));
            }
            Err(e) => insts.push(json!({"name": stem, "config": f, "running": false, "error": format!("{e:#}")})),
        }
    }
    let v = json!({
        "version": VERSION, "api": API, "os": std::env::consts::OS, "exe": std::env::current_exe().ok(), "home": home(), "current": current_link(),
        "current_version": current_version(), "versions": versions_json(&insts),
        "engine": default_engine(), "engine_found": default_engine().is_file(), "data_dir": default_data_dir(),
        "gfx": machine_gfx(), "nvidia": machine_nvidia(), "sm": machine_sm(),
        "instances": insts,
    });
    out(v)
}

/// The installed versions: which is current, which instances are pinned to it, which run it.
fn versions_json(insts: &[Value]) -> Value {
    let cur = current_version();
    let used = versions_in_use();
    Value::Array(
        installed()
            .into_iter()
            .map(|v| {
                let pinned_by: Vec<&str> = insts.iter().filter(|d| d["pinned"].as_str() == Some(&v)).filter_map(|d| d["name"].as_str()).collect();
                let running_by: Vec<&str> = insts.iter().filter(|d| d["running"] == true && d["version"].as_str() == Some(&v)).filter_map(|d| d["name"].as_str()).collect();
                json!({"version": v, "current": cur.as_deref() == Some(&v), "pinned_by": pinned_by, "running": running_by,
                       "in_use": used.iter().any(|(u, _)| *u == v), "gpu_modules": uses_modules(Some(&versions_dir().join(&v))),
                       "modules": modules_json(Some(&versions_dir().join(&v)))})
            })
            .collect(),
    )
}

/// An instance's model directories as they read on this machine, and whether each is there.
fn model_dirs_json(d: &Instance) -> Value {
    json!(d.dirs().roots.iter().map(|p| json!({"path": p, "exists": p.is_dir()})).collect::<Vec<_>>())
}

/// A free port for a new instance: not in any instance file, not taken on this machine.
fn free_port(taken: &[u16]) -> u16 {
    (8300..9000).find(|p| !taken.contains(p) && std::net::TcpListener::bind(("127.0.0.1", *p)).is_ok() && std::net::TcpListener::bind(("0.0.0.0", *p)).is_ok()).unwrap_or(8300)
}

/// `new <name> [--no-engine | --module ID] [--port N] [--model-dir DIR]...`: an instance with a studio port, running the backend of
/// its own the front end put in backends/<name> (else, a source build, the program that starts it), on the kernel library
/// named (else the one the machine's GPU picks), reading the model directories named (paths of this machine, each must
/// be there; none: models/ of the home, made when missing).
pub async fn new(args: &[String]) -> Result<()> {
    let mut name = None;
    let mut port = None;
    let mut module = None;
    let mut model_dirs: Vec<String> = Vec::new();
    let mut no_engine = !cfg!(feature = "engine");
    let usage = "new <name> [--no-engine | --module ID] [--port N] [--model-dir DIR]...";
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--version" => bail!("an instance runs the backend of its own in {}: there is no version to pick ({usage})", backends_dir().display()),
            "--no-engine" => no_engine = true,
            "--module" => module = Some(it.next().ok_or_else(|| anyhow!("--module ID"))?.clone()),
            "--port" => port = Some(it.next().ok_or_else(|| anyhow!("--port N"))?.parse::<u16>()?),
            "--model-dir" => model_dirs.push(it.next().ok_or_else(|| anyhow!("--model-dir DIR"))?.clone()),
            n if name.is_none() && !n.starts_with('-') => name = Some(n.to_owned()),
            other => bail!("unknown argument {other} ({usage})"),
        }
    }
    let name = name.ok_or_else(|| anyhow!("{usage}"))?;
    if !valid_name(&name) {
        bail!("an instance name is letters, digits, - and _ (got {name})");
    }
    if no_engine && module.is_some() {
        bail!("an instance without an engine takes no kernel library");
    }
    let backend = own_backend(&name);
    if let Some(m) = &module {
        if !valid_version(m) {
            bail!("a module id is letters, digits, ., - and + (got {m})");
        }
        engine_module(backend.as_deref(), false, Some(m))?;
    }
    let path = instances_dir().join(format!("{name}.toml"));
    let run = running().await;
    if path.exists() || config_files().iter().any(|f| f.file_stem().is_some_and(|s| s == name.as_str())) || run.iter().any(|r| r.name == name) {
        bail!("there is an instance called {name} already");
    }
    let mut taken: Vec<u16> = run.iter().flat_map(|r| [port_of(&r.listen), port_of(&r.studio)]).flatten().collect();
    for f in config_files() {
        if let Ok(d) = Instance::load(&f) {
            taken.extend(port_of(&d.listen));
            taken.extend(port_of(&d.studio));
        }
    }
    let port = port.unwrap_or_else(|| free_port(&taken));
    let mut d = Instance::default();
    d.name = name.clone();
    d.no_engine = no_engine;
    d.studio = format!("127.0.0.1:{port}");
    // the model directories: each one named must be there (a typo would read as an empty folder)
    d.model_paths = model_dirs.iter().map(|p| p.trim().to_owned()).filter(|p| !p.is_empty()).collect();
    d.model_paths.dedup();
    let dirs = d.dirs();
    if d.model_paths.is_empty() {
        std::fs::create_dir_all(&dirs.roots[0]).with_context(|| format!("making {}", dirs.roots[0].display()))?;
    }
    if let Some(missing) = dirs.roots.iter().find(|p| !p.is_dir()) {
        bail!("model directory {} is not on this machine", missing.display());
    }
    std::fs::create_dir_all(path.parent().unwrap())?;
    d.save(&path)?;
    let _ = std::fs::create_dir_all(plugins_of(&d));
    set_pin(&path, None)?;
    set_module(&path, module.as_deref())?;
    out(json!({"created": path, "name": name, "no_engine": no_engine, "port": port, "studio": d.studio, "version": version_in(backend.as_deref()), "backend": backend,
               "module": module, "model_dirs": model_dirs_json(&d)}))
}

fn tail_text(text: &str, lines: usize) -> String {
    let all: Vec<&str> = text.lines().collect();
    all[all.len().saturating_sub(lines)..].join("\n")
}

/// `start <name | file>`: its systemd unit when scripts/install.sh made one, else this program in the background
/// (its own session, output to $KORAT_HOME/logs/<name>.log). Waits until it answers on its admin socket and port.
pub async fn start(args: &[String]) -> Result<()> {
    let target = args.first().ok_or_else(|| anyhow!("start <name | instance.toml> [options]"))?;
    crate::args::read(&args[1..])?;
    let config = find_config(target).await?;
    out(start_config(&config, &args[1..]).await?)
}

/// `args <name | file> [options | --clear]`: the options an instance starts with; with some, they are kept instead of those there were.
pub async fn args(args: &[String]) -> Result<()> {
    let target = args.first().ok_or_else(|| anyhow!("args <name | instance.toml> [options | --clear]"))?;
    let config = find_config(target).await?;
    let mut inst = Instance::load(&config)?;
    if args.len() > 1 {
        let now: Vec<String> = if args[1] == "--clear" { vec![] } else { args[1..].to_vec() };
        crate::args::read(&now)?;
        inst.args = now;
        inst.save(&config)?;
    }
    out(json!({"name": inst.name, "args": inst.args, "config": config}))
}

/// Starts an instance with its own backend (else, a home of before API 4, the version it is pinned to; else this
/// program).
async fn start_config(config: &Path, options: &[String]) -> Result<Value> {
    let config = config.to_path_buf();
    let mut inst = Instance::load(&config)?;
    // (where it will listen goes by its options too)
    let all = crate::args::read(&[&inst.args[..], options].concat())?;
    inst.start_with(all);
    let sock = inst.admin_socket();
    // (a front end reaches the studio port; a production one the inference API's)
    let port = port_of(&inst.studio).or_else(|| port_of(&inst.listen));
    if let Some(v) = ask(&sock).await {
        return Ok(json!({"running": true, "already": true, "name": inst.name, "port": port, "pid": v["pid"], "config": config, "version": v["version"]}));
    }
    let dir = runs_from(&config);
    let (exe, version) = match (&dir, pinned(&config)) {
        (Some(d), _) => (d.join(exe_name("korat-serve")), version_in(Some(d))),
        (None, Some(v)) => bail!("{} runs version {v}, which is not installed here: give it a backend of its own (the front end's Backend version)", inst.name),
        (None, None) => (std::env::current_exe()?, VERSION.to_owned()),
    };
    if let Some(p) = pid_running(&config) {
        bail!("{} is running (pid {p}) but its admin socket {} does not answer", inst.name, sock.display());
    }
    let want = chosen_module(&config);
    if !inst.no_engine {
        engine_module(dir.as_deref(), !inst.engine.as_os_str().is_empty(), want.as_deref()).with_context(|| inst.name.clone())?;
    }
    let started = Instant::now();
    let log = log_file(&inst.name);
    let mut child = None;
    let how;
    #[cfg(windows)]
    let mut warning: Option<String> = None;
    if let Some(unit) = unit_for(&config) {
        if !options.is_empty() {
            bail!("{} runs as a service ({unit}): keep its options with it (korat-serve args {} ...)", inst.name, inst.name);
        }
        let (ok, text) = systemctl(&["start", &unit])?;
        if !ok {
            bail!("systemctl --user start {unit}: {}", text.trim());
        }
        how = "systemd";
    } else {
        std::fs::create_dir_all(log.parent().unwrap())?;
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&log)?;
        let from = f.metadata().map(|m| m.len()).unwrap_or(0);
        {
            use std::io::Write;
            let _ = writeln!(f, "==== korat-serve {version} starting {} ====", config.display());
        }
        let mut cmd = std::process::Command::new(&exe);
        cmd.arg(&config).args(options).stdin(std::process::Stdio::null()).stdout(f.try_clone()?).stderr(f);
        if std::env::var_os("RUST_LOG").is_none() {
            cmd.env("RUST_LOG", "info");
        }
        match &want {
            Some(m) => cmd.env("KORAT_MODULE", m),
            None => cmd.env_remove("KORAT_MODULE"),
        };
        if let Some(dir) = config.parent() {
            cmd.current_dir(dir);
        }
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            // SAFETY: setsid(2) only, between fork and exec: the backend outlives the login that started it.
            unsafe {
                cmd.pre_exec(|| {
                    libc::setsid();
                    Ok(())
                });
            }
        }
        #[cfg(unix)]
        let c = cmd.spawn().with_context(|| format!("starting {}", config.display()))?;
        #[cfg(windows)]
        let c = {
            // no console, a process group of its own (no ^C of the console that started it reaches it), and out of
            // the job this program runs in: Windows OpenSSH puts a session's processes in a job it kills when the
            // session ends
            use crate::win::{CREATE_BREAKAWAY_FROM_JOB, CREATE_NEW_PROCESS_GROUP, CREATE_NO_WINDOW, DETACHED_PROCESS, ERROR_ACCESS_DENIED};
            use std::os::windows::process::CommandExt;
            let flags = DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW;
            crate::win::std_handles_not_inherited();
            match cmd.creation_flags(flags | CREATE_BREAKAWAY_FROM_JOB).spawn() {
                Ok(c) => c,
                Err(e) if e.raw_os_error() == Some(ERROR_ACCESS_DENIED as i32) => {
                    // (the job does not let processes leave it)
                    let w = format!("{} starts inside the job of this session (it does not allow breaking away): it may stop when the session that started it ends", inst.name);
                    tracing::warn!("{w}");
                    if let Ok(mut f) = std::fs::OpenOptions::new().append(true).open(&log) {
                        use std::io::Write;
                        let _ = writeln!(f, "warning: {w}");
                    }
                    warning = Some(w);
                    cmd.creation_flags(flags).spawn().with_context(|| format!("starting {}", config.display()))?
                }
                Err(e) => return Err(anyhow::Error::new(e).context(format!("starting {}", config.display()))),
            }
        };
        std::fs::write(pid_file(&inst.name), c.id().to_string())?;
        child = Some((c, from));
        how = "process";
    }
    // up when the admin socket answers and the port takes connections
    loop {
        if let Some((c, from)) = child.as_mut() {
            if let Ok(Some(status)) = c.try_wait() {
                let text = std::fs::read(&log).map(|b| String::from_utf8_lossy(&b[(*from as usize).min(b.len())..]).into_owned()).unwrap_or_default();
                let _ = std::fs::remove_file(pid_file(&inst.name));
                bail!("{} stopped right away ({status}):\n{}", inst.name, tail_text(&text, 30));
            }
        }
        let up = ask(&sock).await.is_some() && port.is_some_and(|p| std::net::TcpStream::connect_timeout(&([127, 0, 0, 1], p).into(), Duration::from_millis(300)).is_ok());
        if up {
            break;
        }
        if started.elapsed() > Duration::from_secs(60) {
            bail!("{} did not come up in 60 s (log: {})", inst.name, log.display());
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    #[allow(unused_mut)]
    let mut v = json!({"running": true, "started": true, "name": inst.name, "port": port, "how": how,
              "pid": child.as_ref().map(|(c, _)| c.id()), "log": log, "config": config, "version": if how == "process" { json!(version) } else { Value::Null }});
    #[cfg(windows)]
    if let Some(w) = warning {
        v["warning"] = json!(w);
    }
    Ok(v)
}

async fn stop_one(config: Option<&Path>, name: &str, sock: Option<&Path>) -> Result<Value> {
    if let Some(unit) = config.and_then(unit_for) {
        if unit_active(&unit) {
            let (ok, text) = systemctl(&["stop", &unit])?;
            if !ok {
                bail!("systemctl --user stop {unit}: {}", text.trim());
            }
            return Ok(json!({"name": name, "stopped": true, "how": "systemd"}));
        }
    }
    let mut pid = None;
    if let Some(s) = sock {
        pid = ask(s).await.and_then(|v| v["pid"].as_u64()).map(|p| p as u32);
    }
    if pid.is_none() {
        pid = std::fs::read_to_string(pid_file(name)).ok().and_then(|t| t.trim().parse().ok()).filter(|p| backend_alive(*p));
    }
    if pid.is_none() {
        pid = config.and_then(pid_running);
    }
    let Some(pid) = pid else {
        return Ok(json!({"name": name, "stopped": false, "running": false}));
    };
    // SAFETY: kill(2) on the backend's pid.
    #[cfg(unix)]
    unsafe { libc::kill(pid as i32, libc::SIGTERM) };
    // (Windows has no SIGTERM: the backend is asked through its admin pipe and shuts down as it does on SIGTERM; one
    // that cannot be asked is ended right away)
    #[cfg(windows)]
    let asked = match sock {
        Some(s) => matches!(
            tokio::time::timeout(Duration::from_secs(3), crate::admin::request(s, "POST", "/shutdown", Some(&json!({})))).await,
            Ok(Ok((200, _)))
        ),
        None => false,
    };
    #[cfg(unix)]
    let asked = true;
    let t = Instant::now();
    while asked && alive(pid) && t.elapsed() < Duration::from_secs(15) {
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    if alive(pid) {
        // SAFETY: as above.
        #[cfg(unix)]
        unsafe { libc::kill(pid as i32, libc::SIGKILL) };
        #[cfg(windows)]
        crate::win::terminate(pid);
    }
    let _ = std::fs::remove_file(pid_file(name));
    Ok(json!({"name": name, "stopped": true, "pid": pid}))
}

/// `stop <name | file>` or `stop --all` (every backend running on this machine).
pub async fn stop(args: &[String]) -> Result<()> {
    let target = args.first().ok_or_else(|| anyhow!("stop <name | instance.toml> | --all"))?;
    if target == "--all" {
        let mut done = Vec::new();
        for r in running().await {
            done.push(stop_one(r.config.as_deref(), &r.name, Some(&r.socket)).await?);
        }
        return out(json!({"stopped": done}));
    }
    let config = find_config(target).await?;
    let inst = Instance::load(&config)?;
    let sock = inst.admin_socket();
    out(stop_one(Some(&config), &inst.name, Some(&sock)).await?)
}

/// `use <name | file> [--module ID | auto] [--restart]`, after the front end put another backend in place of the
/// instance's own: the kernel library it runs on from now on (`auto`: the one the machine's GPU picks; left out: the one it
/// named before, when its backend has it, else `auto`). A running one goes on as it is until it restarts; `--restart`
/// restarts it now when it runs another program or module than that.
pub async fn use_backend(args: &[String]) -> Result<()> {
    let restart = args.iter().any(|a| a == "--restart");
    let mut words: Vec<&str> = Vec::new();
    let mut module: Option<Option<String>> = None;
    let mut it = args.iter().filter(|a| *a != "--restart");
    while let Some(a) = it.next() {
        if a == "--module" {
            let m = it.next().ok_or_else(|| anyhow!("--module ID | auto"))?;
            module = Some((m != "auto").then(|| m.clone()));
        } else {
            words.push(a);
        }
    }
    let usage = "use <name | instance.toml> [--module ID | auto] [--restart]";
    let target = match words[..] {
        [t] => t,
        [_, _] => bail!("an instance runs the backend of its own in {}: there is no version to pick ({usage})", backends_dir().display()),
        _ => bail!("{usage}"),
    };
    let config = find_config(target).await?;
    let inst = Instance::load(&config)?;
    if unit_for(&config).is_some() {
        bail!("{} runs as a systemd unit (scripts/install.sh): its unit names the program", inst.name);
    }
    let own = backend_of(&config);
    let dir = runs_from(&config);
    let named_engine = !inst.engine.as_os_str().is_empty();
    let module_before = chosen_module(&config);
    let module = match module {
        Some(m) => m,
        // (the one named before, while the backend has it)
        None => module_before.clone().filter(|m| engine_module(dir.as_deref(), named_engine, Some(m)).is_ok()),
    };
    if module.as_deref().is_some_and(|m| !valid_version(m)) {
        bail!("a module id is letters, digits, ., - and +");
    }
    engine_module(dir.as_deref(), named_engine, module.as_deref())?;
    if own.is_some() {
        // (a pin of before API 4 goes: the instance runs its own backend)
        set_pin(&config, None)?;
    }
    set_module(&config, module.as_deref())?;
    let sock = inst.admin_socket();
    let running = ask(&sock).await;
    // (the program the running one runs now: its folder renamed aside when another backend took its place)
    let now = running.as_ref().and_then(|v| v["pid"].as_u64()).and_then(|p| exe_of_pid(p as u32)).and_then(|e| e.parent().map(Path::to_path_buf));
    let wanted = dir.clone().or_else(|| std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf)));
    let other_program = match (&now, &wanted) {
        (Some(a), Some(b)) => !same_file(a, b),
        _ => true,
    };
    let differs = running.is_some() && (other_program || module_before != module);
    let mut restarted = false;
    if differs && restart {
        stop_one(Some(&config), &inst.name, Some(&sock)).await?;
        start_config(&config, &[]).await?;
        restarted = true;
    }
    out(json!({"name": inst.name, "backend": own, "module": module, "version": would_run(&config), "running": running.is_some(), "restarted": restarted,
               "restart_needed": differs && !restarted}))
}

/// A version installed minutes ago: the step that installed it is about to pin it to an instance.
fn fresh_install(dir: &Path) -> bool {
    std::fs::read_to_string(dir.join(".installed"))
        .ok()
        .and_then(|t| t.trim().parse::<u64>().ok())
        .and_then(|at| std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).ok().map(|now| now.as_secs().saturating_sub(at) < 600))
        .unwrap_or(false)
}

/// Whether a leftover folder (an install that died) is old enough to go: one under way is younger than an hour.
fn stale(e: &std::fs::DirEntry) -> bool {
    e.metadata().and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok()).is_some_and(|age| age > Duration::from_secs(3600))
}

/// The backends/ part of `gc` (and of `rm`): what installs left, backends moved aside that nothing runs any more, and
/// backends of no instance (not one installed minutes ago: the step that installed it is about to make its instance).
fn sweep_backends() -> Result<Vec<String>> {
    let used = programs_in_use(&backends_dir());
    let mut removed = Vec::new();
    let Ok(rd) = std::fs::read_dir(backends_dir()) else { return Ok(removed) };
    for e in rd.flatten() {
        let n = e.file_name().to_string_lossy().into_owned();
        let p = e.path();
        let in_use = used.iter().any(|(u, _)| *u == n);
        let go = if n.starts_with(".incoming.") || n.starts_with(".next.") {
            stale(&e)
        } else if n.starts_with(".old.") {
            !in_use
        } else {
            valid_name(&n) && !instances_dir().join(format!("{n}.toml")).exists() && !in_use && !fresh_install(&p)
        };
        if go && std::fs::remove_dir_all(&p).is_ok() {
            removed.push(format!("backends/{n}"));
        }
    }
    Ok(removed)
}

/// `gc`: deletes what nothing uses: in backends/ (see `sweep_backends`), and the versions of a home of before API 4
/// that no instance is pinned to and no program runs from (with `current` when it pointed at one of them, unless an
/// instance of that home runs on it); and what failed installs left.
pub async fn gc(_args: &[String]) -> Result<()> {
    let mut removed = sweep_backends()?;
    let mut keep: Vec<String> = Vec::new();
    keep.extend(own_version());
    let mut on_current = false;
    for f in config_files() {
        match pinned(&f) {
            Some(v) => keep.push(v),
            None => on_current |= backend_of(&f).is_none() && unit_for(&f).is_none(),
        }
    }
    let cur = current_version();
    if on_current {
        keep.extend(cur.clone());
    }
    let used = versions_in_use();
    if let Ok(rd) = std::fs::read_dir(versions_dir()) {
        for e in rd.flatten() {
            let n = e.file_name().to_string_lossy().into_owned();
            let p = e.path();
            let in_use = used.iter().any(|(u, _)| *u == n);
            let go = if n.starts_with(".incoming.") {
                stale(&e)
            } else if n.starts_with(".old-") {
                !in_use
            } else {
                valid_version(&n) && !keep.contains(&n) && !in_use && !fresh_install(&p)
            };
            if go {
                std::fs::remove_dir_all(&p).with_context(|| format!("deleting {}", p.display()))?;
                removed.push(format!("versions/{n}"));
            }
        }
    }
    // (`current` pointing at a version gone: nothing to run there any more)
    if cur.is_some_and(|c| !versions_dir().join(&c).is_dir()) {
        let c = home().join("current");
        let _ = std::fs::remove_file(&c);
        removed.push("current".into());
    }
    if versions_dir().is_dir() && std::fs::read_dir(versions_dir()).is_ok_and(|mut rd| rd.next().is_none()) {
        let _ = std::fs::remove_dir(versions_dir());
    }
    removed.sort();
    out(json!({"removed": removed, "kept": installed()}))
}

/// `rm <name | file>`: stops the instance and deletes its file, its module choice, its log, its plugins and its backend (a pin of
/// before API 4 too; versions nothing uses any more go with the next `gc`).
pub async fn rm(args: &[String]) -> Result<()> {
    let target = args.first().ok_or_else(|| anyhow!("rm <name | instance.toml>"))?;
    let config = find_config(target).await?;
    let inst = Instance::load(&config)?;
    if unit_for(&config).is_some() {
        bail!("{} runs as a systemd unit (scripts/install.sh): remove it with its unit", inst.name);
    }
    let sock = inst.admin_socket();
    let backend = backend_of(&config);
    let stopped = stop_one(Some(&config), &inst.name, Some(&sock)).await?;
    std::fs::remove_file(&config).with_context(|| format!("deleting {}", config.display()))?;
    let _ = set_pin(&config, None);
    let _ = set_module(&config, None);
    let _ = std::fs::remove_file(log_file(&inst.name));
    // (its own folder alone: one it was given stays)
    if valid_name(&inst.name) {
        let _ = std::fs::remove_dir_all(home().join("plugins").join(&inst.name));
    }
    let stem = config.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let backend_error = match &backend {
        Some(d) => remove_program_dir(d, &stem).err().map(|e| format!("{e:#}")),
        None => None,
    };
    // (its backends moved aside before, now that it does not run)
    let swept = sweep_backends().unwrap_or_default();
    out(json!({"name": inst.name, "removed": config, "stopped": stopped["stopped"], "backend": backend, "backend_removed": backend.is_some() && backend_error.is_none(),
               "backend_error": backend_error, "swept": swept}))
}

/// `log <name | file> [lines]`
pub async fn log(args: &[String]) -> Result<()> {
    let target = args.first().ok_or_else(|| anyhow!("log <name | instance.toml> [lines]"))?;
    let lines: usize = args.get(1).and_then(|n| n.parse().ok()).unwrap_or(200);
    let config = find_config(target).await?;
    let inst = Instance::load(&config)?;
    if let Some(unit) = unit_for(&config) {
        let o = std::process::Command::new("journalctl").args(["--user", "-u", &unit, "-n", &lines.to_string(), "--no-pager"]).output()?;
        print!("{}", String::from_utf8_lossy(&o.stdout));
        return Ok(());
    }
    // (backends the app of earlier versions started log in ~/.cache/korat)
    let stem = config.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    for f in [log_file(&inst.name), user_home().join(".cache/korat").join(format!("{stem}.log"))] {
        if let Ok(text) = std::fs::read_to_string(&f) {
            println!("{}", tail_text(&text, lines));
            return Ok(());
        }
    }
    println!("(no log yet: {})", log_file(&inst.name).display());
    Ok(())
}

/// `link [dir]`: $KORAT_HOME/current -> the folder of this program (or the one given).
pub fn link(args: &[String]) -> Result<()> {
    let target = match args.first() {
        Some(d) => canonical(Path::new(d)).with_context(|| format!("no folder {d}"))?,
        None => exe_dir().ok_or_else(|| anyhow!("cannot tell where this program is"))?,
    };
    if !target.join(exe_name("korat-serve")).is_file() {
        bail!("{} has no {}", target.display(), exe_name("korat-serve"));
    }
    let h = home();
    std::fs::create_dir_all(&h)?;
    let tmp = h.join(".current.tmp");
    let _ = std::fs::remove_file(&tmp);
    #[cfg(unix)]
    std::os::unix::fs::symlink(&target, &tmp)?;
    // (Windows: a text file with the folder's path, see current_link; a link or folder made by hand before goes)
    #[cfg(windows)]
    {
        std::fs::write(&tmp, format!("{}\n", target.display()))?;
        let cur = h.join("current");
        if std::fs::symlink_metadata(&cur).is_ok_and(|m| m.is_dir() || m.file_type().is_symlink()) {
            let _ = std::fs::remove_dir(&cur).or_else(|_| std::fs::remove_file(&cur));
        }
    }
    std::fs::rename(&tmp, h.join("current"))?;
    out(json!({"current": target, "home": h}))
}

pub fn version() -> Result<()> {
    if !cfg!(feature = "engine") {
        return out(json!({"version": VERSION, "api": API, "engine": false, "home": home(), "credits": crate::args::credits()}));
    }
    out(json!({"version": VERSION, "api": API, "license": env!("CARGO_PKG_LICENSE"), "os": std::env::consts::OS, "exe": std::env::current_exe().ok(), "engine": default_engine(), "engine_found": default_engine().is_file(),
               "gpu_modules": uses_modules(None), "modules": modules_json(None),
               "module": engine_module(None, false, wanted_module().as_deref()).ok().flatten().map(|(id, _)| id),
               "installed": installed(), "current_version": current_version(), "home": home(), "credits": crate::args::credits()}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_and_ports() {
        assert!(valid_name("moss-2_a"));
        assert!(!valid_name("a b") && !valid_name("../x") && !valid_name(""));
        assert_eq!(port_of("0.0.0.0:8300"), Some(8300));
        assert_eq!(port_of("[::1]:8301"), Some(8301));
        assert_eq!(tail_text("a\nb\nc", 2), "b\nc");
    }

    #[test]
    fn versions() {
        assert!(valid_version("0.4.0") && valid_version("1.2.3-rc1"));
        assert!(!valid_version(".old-0.4.0-12") && !valid_version("../x") && !valid_version(""));
        assert!(version_key("0.10.0") > version_key("0.9.3"));
        assert_eq!(pin_file(Path::new("/h/deploy/moss.toml")), Path::new("/h/deploy/moss.version"));
        // a program installed in a home takes that home
        assert_eq!(home_of_program(Path::new("/u/k/backends/moss")).as_deref(), Some(Path::new("/u/k")));
        assert_eq!(home_of_program(Path::new("/u/k/backends/.old.moss.12")).as_deref(), Some(Path::new("/u/k")));
        assert_eq!(home_of_program(Path::new("/u/.korat/versions/1.0.0")).as_deref(), Some(Path::new("/u/.korat")));
        assert_eq!(home_of_program(Path::new("/u/Korat/target/release")), None, "a source build: the default home");
    }

    #[test]
    fn modules() {
        let m = |id: &str, v: Value| (id.to_owned(), v);
        let mods = vec![
            m("cuda12", json!({"vendor": "nvidia"})),
            m("gfx1201", json!({"vendor": "amd", "gfx": ["gfx1201"]})),
            m("rocm7", json!({"vendor": "amd", "gfx": []})),
        ];
        let gfx = |g: &[&str]| g.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let id = |p: Option<&(String, Value)>| p.map(|x| x.0.clone());
        // the machine's GPU listed, before the module for every AMD GPU, whatever the order of the GPUs
        assert_eq!(id(pick_module(&mods, &gfx(&["gfx1036", "gfx1201"]), false)), Some("gfx1201".into()));
        assert_eq!(id(pick_module(&mods, &gfx(&["gfx1100"]), false)), Some("rocm7".into()));
        assert_eq!(id(pick_module(&mods, &[], true)), Some("cuda12".into()));
        assert_eq!(id(pick_module(&mods[1..2], &gfx(&["gfx1100"]), false)), None);
        assert_eq!(id(pick_module(&mods, &[], false)), None);
        // Blackwell's module for Blackwell cards alone, never an AMD one for an NVIDIA card
        let bw = vec![mods[2].clone(), m("blackwell", json!({"vendor": "nvidia", "gfx": ["sm_120"]}))];
        assert_eq!(id(pick_module(&bw, &gfx(&["sm_120"]), true)), Some("blackwell".into()));
        assert_eq!(id(pick_module(&bw, &[], true)), None, "an RTX 40 card");
        assert_eq!(id(pick_module(&bw, &gfx(&["gfx1036", "sm_120"]), true)), Some("rocm7".into()));
        assert_eq!((sm_of_pci(0x2b85), sm_of_pci(0x2bb1), sm_of_pci(0x2f04), sm_of_pci(0x2684), sm_of_pci(0x2e12)), (Some("sm_120"), Some("sm_120"), Some("sm_120"), None, None));
        // the RDNA4 module (gfx12-generic code) for both RDNA4 processors, before the ROCm one
        let rdna4 = vec![mods[2].clone(), m("rdna4", json!({"vendor": "amd", "gfx": ["gfx1200", "gfx1201"]}))];
        assert_eq!(id(pick_module(&rdna4, &gfx(&["gfx1200"]), false)), Some("rdna4".into()));
        assert_eq!(id(pick_module(&rdna4, &gfx(&["gfx1036", "gfx1201"]), false)), Some("rdna4".into()));
        assert_eq!(id(pick_module(&rdna4, &gfx(&["gfx1100"]), false)), Some("rocm7".into()));
        // a version without a manifest (a source build) needs no module
        assert!(engine_module(Some(Path::new("/nonexistent/korat-0.0.0")), false, None).unwrap().is_none());
        assert_eq!(module_file(Path::new("/h/instances/moss.toml")), Path::new("/h/instances/moss.module"));
    }

    /// Windows: GPUs by PCI hardware id, and paths without the \\?\ prefix canonicalize puts on them.
    #[test]
    fn windows_ids_and_paths() {
        assert_eq!(pci_ids(r"PCI\VEN_1002&DEV_7550&SUBSYS_24121EAE&REV_C0"), Some((0x1002, 0x7550)));
        assert_eq!(pci_ids(r"pci\ven_10de&dev_2684&subsys_16f310de"), Some((0x10de, 0x2684)));
        assert_eq!(pci_ids(r"ROOT\BasicDisplay"), None);
        assert_eq!(gfx_of_pci_id(r"PCI\VEN_1002&DEV_7550&SUBSYS_24121EAE&REV_C0"), Some("gfx1201"));
        assert_eq!(gfx_of_pci_id(r"PCI\VEN_1002&DEV_7591&REV_C0"), Some("gfx1200"));
        assert_eq!(gfx_of_pci_id(r"PCI\VEN_1002&DEV_164E&REV_C1"), None, "an AMD id not in the table: no target");
        assert_eq!(gfx_of_pci_id(r"PCI\VEN_10DE&DEV_7550"), None, "not AMD");
        assert_eq!(strip_verbatim(r"\\?\C:\Users\me\.korat\versions").as_deref(), Some(r"C:\Users\me\.korat\versions"));
        assert_eq!(strip_verbatim(r"\\?\UNC\server\share\x").as_deref(), Some(r"\\server\share\x"));
        assert_eq!(strip_verbatim(r"C:\x"), None);
        assert_eq!(strip_verbatim(&format!(r"\\?\C:\{}", "a".repeat(300))), None, "too long to go without the prefix");
    }
}
