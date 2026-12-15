//! This computer as the backend's machine where machine.rs's POSIX shell scripts cannot run (Windows): the same steps
//! in Rust, on the same folders and with the same answers, so the rest of the app cannot tell the two apart. The
//! backend's home ($KORAT_HOME, default ~/.korat: %USERPROFILE%\.korat on Windows), the backend of an instance's own
//! (backends/<name>/), and installing one (`.next.<name>`, then put in place) are as machine.rs describes; packages are
//! the release index's Windows zips, which this app downloads itself.
//!
//! Written for any OS (the tests run it on the build machine); only `probe`'s look at the hardware is Windows-only.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use crate::conn::ConnSettings;
use crate::machine::{Kind, Listing, Probe, Ran, Reach};

/// A program's file name on this system ("korat-serve.exe" on Windows).
pub fn exe(name: &str) -> String {
    format!("{name}{}", std::env::consts::EXE_SUFFIX)
}

/// The library a GPU module's engine half is on this system.
fn gpu_library() -> &'static str {
    if cfg!(windows) { "korat-gpu.dll" } else { "libkorat-gpu.so" }
}

/// A path as the settings and model directories give it: `~`, `~/…` and `~\…` under the user's home.
pub fn expand(p: &str) -> PathBuf {
    let p = p.trim();
    let home = crate::machine::home_dir();
    if p == "~" {
        return home;
    }
    match p.strip_prefix("~/").or_else(|| p.strip_prefix("~\\")) {
        Some(rest) => home.join(rest),
        None => PathBuf::from(p),
    }
}

/// The backend's home: the settings' install folder, else $KORAT_HOME, else ~/.korat.
pub fn home(s: &ConnSettings) -> PathBuf {
    if !s.home.trim().is_empty() {
        return expand(&s.home);
    }
    match std::env::var_os("KORAT_HOME").filter(|v| !v.is_empty()) {
        Some(h) => PathBuf::from(h),
        None => crate::machine::home_dir().join(".korat"),
    }
}

fn backends(s: &ConnSettings) -> PathBuf {
    home(s).join("backends")
}

/// The instance's own backend program, else (a home of before backends of their own) `current`'s.
pub fn program(s: &ConnSettings) -> Option<PathBuf> {
    let own = backends(s).join(&s.name).join(exe("korat-serve"));
    if !s.name.is_empty() && own.is_file() {
        return Some(own);
    }
    // (`current` is a folder link, or on Windows a text file with the folder's path)
    let cur = home(s).join("current");
    let dir = std::fs::read_link(&cur).ok().or_else(|| std::fs::read_to_string(&cur).ok().map(|t| PathBuf::from(t.trim())).filter(|p| !p.as_os_str().is_empty()));
    dir.map(|d| d.join(exe("korat-serve"))).filter(|p| p.is_file())
}

/// Runs the instance's backend program with these words, as machine.rs's `backend` does there: exit 127 when there is
/// none.
pub fn run(s: &ConnSettings, words: &[&str], timeout: Duration) -> Result<Ran, Reach> {
    match program(s) {
        Some(p) => run_program(&p, words, s, timeout),
        None => Ok(Ran { ok: false, code: Some(127), out: String::new(), err: "No such file or directory".into() }),
    }
}

fn run_program(prog: &Path, words: &[&str], s: &ConnSettings, timeout: Duration) -> Result<Ran, Reach> {
    let mut c = crate::proc::command(prog);
    c.args(words);
    if !s.home.trim().is_empty() {
        c.env("KORAT_HOME", home(s));
    }
    c.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = c.spawn().map_err(|e| Reach::Other(format!("启动 {} 失败：{e}", prog.display())))?;
    let mut out = child.stdout.take().expect("stdout");
    let mut err = child.stderr.take().expect("stderr");
    let read_out = std::thread::spawn(move || {
        let mut b = Vec::new();
        let _ = out.read_to_end(&mut b);
        b
    });
    let read_err = std::thread::spawn(move || {
        let mut b = Vec::new();
        let _ = err.read_to_end(&mut b);
        b
    });
    let started = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) if started.elapsed() > timeout => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(Reach::Other("超时".into()));
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(20)),
            Err(e) => return Err(Reach::Other(e.to_string())),
        }
    };
    let text = |b: Vec<u8>| String::from_utf8_lossy(&b).into_owned();
    Ok(Ran { ok: status.success(), code: status.code(), out: text(read_out.join().unwrap_or_default()), err: text(read_err.join().unwrap_or_default()) })
}

// ---------------------------------------------------------------- what this computer is

/// AMD GPUs by PCI device id (the Windows driver names only the product; the backend's home.rs has the same table):
/// their gfx target as the kernel driver of Linux numbers it (120001 = gfx1201).
#[cfg_attr(not(windows), allow(dead_code))]
const AMD_GFX: &[(u16, u64)] = &[
    // Navi 48: RX 9070 XT / 9070 / 9070 GRE / AI PRO R9700
    (0x7550, 120001),
    (0x7551, 120001),
    // Navi 44: RX 9060 XT / 9060
    (0x7590, 120000),
    (0x7591, 120000),
];

/// (vendor, device) of a PCI hardware id ("PCI\VEN_1002&DEV_7550&SUBSYS_...&REV_C0", any case).
#[cfg_attr(not(windows), allow(dead_code))]
pub fn pci_ids(hardware_id: &str) -> Option<(u16, u16)> {
    let id = hardware_id.to_ascii_uppercase();
    let rest = id.strip_prefix("PCI\\")?;
    let field = |key: &str| -> Option<u16> {
        let at = rest.find(key)? + key.len();
        u16::from_str_radix(rest.get(at..at + 4)?, 16).ok()
    };
    Some((field("VEN_")?, field("DEV_")?))
}

/// The probe lines (machine.rs's PROBE says what each is) of a display adapter: an AMD GPU of the table, an NVIDIA one.
#[cfg_attr(not(windows), allow(dead_code))]
pub fn adapter_line(hardware_id: &str, desc: &str, memory: u64) -> Option<String> {
    match pci_ids(hardware_id)? {
        (0x1002, dev) => AMD_GFX.iter().find(|(d, _)| *d == dev).map(|(_, v)| format!("gpu={v} {memory}")),
        (0x10de, _) => Some(format!("nvgpu={} {}", memory >> 20, if desc.trim().is_empty() { "NVIDIA GPU" } else { desc.trim() })),
        _ => None,
    }
}

/// The names instances have here: instance files and backends of their own.
fn names(s: &ConnSettings) -> Vec<String> {
    let mut out = Vec::new();
    let h = home(s);
    for e in std::fs::read_dir(h.join("instances")).into_iter().flatten().flatten() {
        let p = e.path();
        if p.extension().is_some_and(|x| x == "toml") {
            out.extend(p.file_stem().map(|n| n.to_string_lossy().into_owned()));
        }
    }
    for e in std::fs::read_dir(h.join("backends")).into_iter().flatten().flatten() {
        let n = e.file_name().to_string_lossy().into_owned();
        if !n.starts_with('.') && e.path().join(exe("korat-serve")).is_file() {
            out.push(n);
        }
    }
    out
}

/// Looks at this computer (reads only), with the answer machine.rs's PROBE gives.
pub fn probe(s: &ConnSettings) -> Probe {
    let mut lines: Vec<String> = Vec::new();
    let host = std::env::var("COMPUTERNAME").or_else(|_| std::env::var("HOSTNAME")).unwrap_or_default();
    lines.push(format!("hostname={host}"));
    lines.push(format!("arch={}", std::env::consts::ARCH));
    lines.push(format!("threads={}", std::thread::available_parallelism().map(|n| n.get()).unwrap_or(0)));
    #[cfg(windows)]
    {
        lines.push("os=Windows".into());
        lines.push(format!("osname={}", crate::win::os_name()));
        lines.push(format!("cpu={}", crate::win::cpu_name()));
        lines.push(format!("ram={}", crate::win::ram()));
        lines.extend(crate::win::display_adapters().iter().filter_map(|a| adapter_line(&a.hardware_id, &a.desc, a.memory)));
        // (the driver's device node of Linux has no counterpart: the display driver is what HIP needs)
        lines.push("kfd=ok".into());
    }
    #[cfg(not(windows))]
    lines.push(format!("os={}", std::env::consts::OS));
    lines.push(format!("home={}", home(s).display()));
    lines.extend(names(s).into_iter().map(|n| format!("name={n}")));
    if !s.name.is_empty() {
        match program(s) {
            Some(p) => {
                lines.push(format!("bin={}", p.display()));
                let (body, code) = match run_program(&p, &["ls"], s, Duration::from_secs(30)) {
                    Ok(r) => (format!("{}{}", r.out, r.err), r.code.unwrap_or(1)),
                    Err(e) => (e.words("这台电脑"), 1),
                };
                lines.push(format!("---ls---\n{body}\n---ls-exit={code}"));
            }
            None => lines.push(format!("bin-missing={}", backends(s).join(&s.name).join(exe("korat-serve")).display())),
        }
    }
    crate::machine::parse_probe(&(lines.join("\n") + "\n"))
}

// ---------------------------------------------------------------- putting a backend here

/// A rename that tries again for a while: on Windows a file just written is often held for a moment by a virus
/// scanner, and a folder with a running program in it cannot move at all.
fn rename(from: &Path, to: &Path) -> std::io::Result<()> {
    let started = Instant::now();
    loop {
        match std::fs::rename(from, to) {
            Ok(()) => return Ok(()),
            Err(e) if started.elapsed() > Duration::from_secs(8) => return Err(e),
            Err(_) => std::thread::sleep(Duration::from_millis(250)),
        }
    }
}

/// A folder deleted when it goes out of scope.
struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn unix_seconds() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// Puts a package (a zip of the release index, here already) into the backend being made for instance `name`, as
/// machine.rs's INSTALL does: a trunk becomes backends/.next.<name> (whatever was there before goes), a device module
/// of `version` its modules/<module>. Answers the version (or the module) installed.
pub fn install(s: &ConnSettings, kind: Kind, name: &str, version: &str, module: &str, package: &Path, sha: &str) -> Result<String, String> {
    let h = home(s);
    for d in ["backends", "instances", "logs", "models"] {
        std::fs::create_dir_all(h.join(d)).map_err(|e| format!("建不了 {}：{e}", h.join(d).display()))?;
    }
    let b = h.join("backends");
    let next = b.join(format!(".next.{name}"));
    let prefix = if kind == Kind::Module {
        if !next.join(exe("korat-serve")).is_file() {
            return Err(format!("这台电脑上还没有给实例 {name} 装的后端：先装它，再装它的设备模块"));
        }
        format!("korat-module-{module}-")
    } else {
        "korat-backend-".to_owned()
    };
    if !sha.is_empty() && crate::machine::sha256_file(package).as_deref() != Some(sha) {
        return Err("安装包校验不对（下载坏了？）".into());
    }
    let t = Scratch(b.join(format!(".incoming.{}", fastrand::u64(..))));
    let x = t.0.join("x");
    std::fs::create_dir_all(&x).map_err(|e| e.to_string())?;
    let file = std::fs::File::open(package).map_err(|e| format!("{}：{e}", package.display()))?;
    let mut zip = zip::ZipArchive::new(file).map_err(|_| format!("{} 不是这台电脑用的安装包（zip）", package.display()))?;
    zip.extract(&x).map_err(|e| format!("解压 {} 失败：{e}", package.display()))?;
    let d = std::fs::read_dir(&x)
        .map_err(|e| e.to_string())?
        .flatten()
        .map(|e| e.path())
        .find(|p| p.is_dir() && p.file_name().is_some_and(|n| n.to_string_lossy().starts_with(&prefix)))
        .ok_or_else(|| if kind == Kind::Module { format!("这个安装包不是设备模块 {module}") } else { "这个安装包里没有 korat-serve".to_owned() })?;
    let tail = d.file_name().map(|n| n.to_string_lossy()[prefix.len()..].to_owned()).unwrap_or_default();
    if kind == Kind::Module {
        if !d.join("module.json").is_file() || !d.join("lib").join(gpu_library()).is_file() {
            return Err(format!("这个安装包不是设备模块 {module}（没有 module.json 和 lib/{}）", gpu_library()));
        }
        if tail != version {
            return Err(format!("这个设备模块是后端 {tail} 的，不是 {version} 的"));
        }
        let to = next.join("modules").join(module);
        std::fs::create_dir_all(next.join("modules")).map_err(|e| e.to_string())?;
        if to.exists() {
            rename(&to, &t.0.join("old")).map_err(|e| format!("换不掉旧的设备模块：{e}"))?;
        }
        rename(&d, &to).map_err(|e| format!("放不好设备模块：{e}"))?;
        return Ok(module.to_owned());
    }
    let prog = d.join(exe("korat-serve"));
    if !prog.is_file() {
        return Err("这个安装包里没有 korat-serve".into());
    }
    match run_program(&prog, &["version"], s, Duration::from_secs(60)) {
        Ok(r) if r.ok => {}
        Ok(r) => return Err(format!("安装包里的 korat-serve 在这台电脑上跑不起来：{}", r.err.trim())),
        Err(e) => return Err(format!("安装包里的 korat-serve 在这台电脑上跑不起来：{}", e.words("这台电脑"))),
    }
    if !sha.is_empty() {
        let _ = std::fs::write(d.join(".sha256"), format!("{sha}\n"));
    }
    // (when it came: `gc` leaves a backend of no instance alone for a while after, so the step that makes it gets to it)
    let _ = std::fs::write(d.join(".installed"), format!("{}\n", unix_seconds()));
    if next.exists() {
        rename(&next, &t.0.join("old")).map_err(|e| format!("换不掉之前装了一半的后端：{e}"))?;
    }
    rename(&d, &next).map_err(|e| format!("放不好后端：{e}"))?;
    Ok(tail)
}

/// A name to move instance `name`'s backend aside to (`gc` deletes any `.old.*` nothing runs from).
fn aside(b: &Path, name: &str) -> PathBuf {
    let p = b.join(format!(".old.{name}.{}", std::process::id()));
    if p.exists() { b.join(format!(".old.{name}.{}.{}", std::process::id(), fastrand::u32(..))) } else { p }
}

/// Puts the backend made for instance `name` in place, as COMMIT does: the one it had moves aside (`gc` deletes it).
pub fn commit(s: &ConnSettings, name: &str) -> Result<PathBuf, String> {
    let b = backends(s);
    let next = b.join(format!(".next.{name}"));
    if !next.join(exe("korat-serve")).is_file() {
        return Err(format!("没有给实例 {name} 装好的后端"));
    }
    let to = b.join(name);
    if to.exists() {
        rename(&to, &aside(&b, name)).map_err(|e| format!("实例 {name} 的后端还在用（{e}）：先关掉它再试"))?;
    }
    rename(&next, &to).map_err(|e| e.to_string())?;
    Ok(to)
}

/// What making instance `name` left when it failed, as DISCARD: the backend being made, and (a new instance whose
/// instance file was not made) the one put in place for it.
pub fn discard(s: &ConnSettings, name: &str, new: bool) {
    let b = backends(s);
    let _ = std::fs::remove_dir_all(b.join(format!(".next.{name}")));
    if new && !home(s).join("instances").join(format!("{name}.toml")).exists() {
        let _ = std::fs::remove_dir_all(b.join(name));
    }
}

/// After `rm`: the backend of instance `name` when it is still here (its own program, which ran `rm`, could not delete
/// the folder it runs from on Windows) and the instance is gone.
pub fn drop_backend(s: &ConnSettings, name: &str) {
    let b = backends(s);
    let dir = b.join(name);
    if name.is_empty() || !dir.exists() || home(s).join("instances").join(format!("{name}.toml")).exists() {
        return;
    }
    let old = aside(&b, name);
    if rename(&dir, &old).is_ok() {
        let _ = std::fs::remove_dir_all(&old);
    }
}

/// A model directory as `new --model-dir` reads it here: ~ for the home, relative ones under the backend's home; None
/// for one with a variable (left to `new`).
fn dir_path(s: &ConnSettings, d: &str) -> Option<PathBuf> {
    let d = d.trim();
    if d.contains('$') || d.contains('%') {
        return None;
    }
    let p = expand(d);
    Some(if p.is_absolute() || d == "~" || d.starts_with("~/") || d.starts_with("~\\") { p } else { home(s).join(d) })
}

/// The model directories among `dirs` that are not here.
pub fn missing_dirs(s: &ConnSettings, dirs: &[String]) -> Vec<String> {
    dirs.iter().filter(|d| dir_path(s, d).is_some_and(|p| !p.is_dir())).cloned().collect()
}

/// A folder here as LIST_DIR lists one (the folder browser; on this computer the system's folder dialog is used).
pub fn list_dir(s: &ConnSettings, path: &str, relative_to_home: bool) -> Listing {
    let user = crate::machine::home_dir();
    let p = path.trim();
    let mut d = if p.is_empty() || p == "~" {
        user.clone()
    } else {
        let e = expand(p);
        if e.is_absolute() || p.starts_with('~') {
            e
        } else if relative_to_home {
            user.join(p)
        } else {
            home(s).join(p)
        }
    };
    while !d.is_dir() {
        match d.parent() {
            Some(up) => d = up.to_path_buf(),
            None => break,
        }
    }
    let slash = |p: &Path| p.display().to_string().replace('\\', "/");
    let mut l = Listing { home: slash(&user), path: slash(&d), ..Listing::default() };
    let Ok(rd) = std::fs::read_dir(&d) else {
        l.denied = true;
        return l;
    };
    for e in rd.flatten().take(5000) {
        let n = e.file_name().to_string_lossy().into_owned();
        let Ok(m) = std::fs::metadata(e.path()) else { continue };
        if m.is_dir() {
            l.dirs.push(n);
        } else if [".safetensors", ".gguf", ".pth", ".sft"].iter().any(|x| n.ends_with(x)) {
            l.files.push((n, m.len()));
        }
    }
    l.dirs.sort_by_key(|d| (d.starts_with('.'), d.to_lowercase()));
    l.files.sort_by_key(|f| f.0.to_lowercase());
    l
}

/// Stops every backend here and deletes the backend's home (models elsewhere stay), as UNINSTALL. Answers what went.
pub fn uninstall(s: &ConnSettings) -> Result<String, String> {
    let h = home(s);
    let user = crate::machine::home_dir();
    if h.as_os_str().is_empty() || h.parent().is_none() || h == user {
        return Err(format!("不删 {}", h.display()));
    }
    let mut progs: Vec<PathBuf> = std::fs::read_dir(h.join("backends")).into_iter().flatten().flatten().map(|e| e.path().join(exe("korat-serve"))).filter(|p| p.is_file()).collect();
    progs.extend(program(&ConnSettings { name: String::new(), ..s.clone() }));
    if let Some(p) = progs.first() {
        let _ = run_program(p, &["stop", "--all"], s, Duration::from_secs(60));
    }
    let started = Instant::now();
    loop {
        match std::fs::remove_dir_all(&h) {
            Ok(()) => return Ok(h.display().to_string()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(h.display().to_string()),
            Err(e) if started.elapsed() > Duration::from_secs(10) => return Err(format!("卸载失败：删不掉 {}（{e}）", h.display())),
            Err(_) => std::thread::sleep(Duration::from_millis(300)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conn::Mode;
    #[cfg(unix)]
    use std::io::Write;

    fn settings(root: &Path, name: &str) -> ConnSettings {
        ConnSettings { mode: Mode::Local, name: name.into(), home: root.display().to_string(), ..ConnSettings::default() }
    }

    /// A zip with these files (path, contents).
    #[cfg(unix)]
    fn zip_of(path: &Path, files: &[(&str, &str)]) {
        let mut z = zip::ZipWriter::new(std::fs::File::create(path).unwrap());
        for (name, text) in files {
            z.start_file(*name, zip::write::SimpleFileOptions::default()).unwrap();
            z.write_all(text.as_bytes()).unwrap();
        }
        z.finish().unwrap();
    }

    /// A stand-in korat-serve: a shell script that answers `version` and `ls`.
    #[cfg(unix)]
    const FAKE: &str = "#!/bin/sh\ncase \"$1\" in version) echo '{\"version\": \"1.0.0\", \"api\": 5}' ;; ls) echo '{\"version\": \"1.0.0\", \"api\": 5, \"instances\": [{\"name\": \"k\", \"running\": false}]}' ;; *) echo \"$@\" ;; esac\n";

    #[test]
    fn gpus_by_pci_id() {
        assert_eq!(pci_ids(r"PCI\VEN_1002&DEV_7550&SUBSYS_24121EAE&REV_C0"), Some((0x1002, 0x7550)));
        assert_eq!(adapter_line(r"PCI\VEN_1002&DEV_7550&SUBSYS_24121EAE&REV_C0", "AMD Radeon RX 9070 XT", 17095983104).as_deref(), Some("gpu=120001 17095983104"));
        assert_eq!(adapter_line(r"pci\ven_1002&dev_7591&rev_c0", "", 0).as_deref(), Some("gpu=120000 0"));
        assert_eq!(adapter_line(r"PCI\VEN_1002&DEV_164E&REV_C1", "AMD Radeon(TM) Graphics", 0), None, "an iGPU not in the table");
        assert_eq!(adapter_line(r"PCI\VEN_10DE&DEV_2684", "NVIDIA GeForce RTX 4090", 24 << 30).as_deref(), Some("nvgpu=24576 NVIDIA GeForce RTX 4090"));
        let p = crate::machine::parse_probe("os=Windows\ngpu=120001 17095983104\nkfd=ok\n");
        assert_eq!(p.gfx(), ["gfx1201"]);
        assert!(p.problems().is_empty(), "{:?}", p.problems());
        assert_eq!(p.os_key(), "windows");
    }

    #[test]
    fn model_dirs_here() {
        let root = std::env::temp_dir().join(format!("korat-local-dirs-{}", fastrand::u64(..)));
        std::fs::create_dir_all(root.join("models")).unwrap();
        let s = settings(&root, "k");
        let dirs = vec!["models".to_owned(), "nope".to_owned(), "$X/m".to_owned(), root.join("models").display().to_string(), "~".to_owned()];
        assert_eq!(missing_dirs(&s, &dirs), ["nope"]);
        std::fs::write(root.join("models/a.safetensors"), b"x").unwrap();
        let l = list_dir(&s, "models", false);
        assert_eq!(l.files, [("a.safetensors".to_owned(), 1)]);
        assert!(l.path.ends_with("/models"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn install_commit_and_the_rest() {
        let root = std::env::temp_dir().join(format!("korat-local-{}", fastrand::u64(..)));
        let pk = root.join("pk");
        std::fs::create_dir_all(&pk).unwrap();
        let home = root.join("home");
        let s = settings(&home, "k");
        // a trunk and its module, as package_win.py packs them
        zip_of(&pk.join("t.zip"), &[("korat-backend-1.0.0/korat-serve", FAKE), ("korat-backend-1.0.0/manifest.json", "{}")]);
        zip_of(&pk.join("m.zip"), &[("korat-module-rdna4-1.0.0/module.json", "{}"), ("korat-module-rdna4-1.0.0/lib/libkorat-gpu.so", "")]);
        // (no Unix mode in this zip: the program does not run here, which install must notice)
        let sha = crate::machine::sha256_file(&pk.join("t.zip")).unwrap();
        assert_eq!(install(&s, Kind::Module, "k", "1.0.0", "rdna4", &pk.join("m.zip"), ""), Err("这台电脑上还没有给实例 k 装的后端：先装它，再装它的设备模块".into()));
        let e = install(&s, Kind::Backend, "k", "1.0.0", "", &pk.join("t.zip"), "00");
        assert_eq!(e, Err("安装包校验不对（下载坏了？）".into()));
        // a program that does not run is refused
        assert!(install(&s, Kind::Backend, "k", "1.0.0", "", &pk.join("t.zip"), &sha).unwrap_err().contains("跑不起来"));
        // with a zip that keeps the mode: written by hand
        {
            let mut z = zip::ZipWriter::new(std::fs::File::create(pk.join("t.zip")).unwrap());
            z.start_file("korat-backend-1.0.0/korat-serve", zip::write::SimpleFileOptions::default().unix_permissions(0o755)).unwrap();
            z.write_all(FAKE.as_bytes()).unwrap();
            z.finish().unwrap();
        }
        let sha = crate::machine::sha256_file(&pk.join("t.zip")).unwrap();
        assert_eq!(install(&s, Kind::Backend, "k", "1.0.0", "", &pk.join("t.zip"), &sha), Ok("1.0.0".into()));
        let next = home.join("backends/.next.k");
        assert!(next.join("korat-serve").is_file() && next.join(".installed").is_file());
        assert_eq!(std::fs::read_to_string(next.join(".sha256")).unwrap().trim(), sha);
        assert!(install(&s, Kind::Module, "k", "1.1.0", "rdna4", &pk.join("m.zip"), "").unwrap_err().contains("不是 1.1.0 的"));
        assert_eq!(install(&s, Kind::Module, "k", "1.0.0", "rdna4", &pk.join("m.zip"), ""), Ok("rdna4".into()));
        assert!(next.join("modules/rdna4/lib/libkorat-gpu.so").is_file());
        // nothing left over from the installs
        assert_eq!(std::fs::read_dir(home.join("backends")).unwrap().count(), 1);
        // before it is in place, the instance has no program; then it does, and the backend answers
        assert_eq!(run(&s, &["ls"], Duration::from_secs(10)).unwrap().code, Some(127));
        assert_eq!(commit(&s, "k").unwrap(), home.join("backends/k"));
        let r = run(&s, &["ls"], Duration::from_secs(10)).unwrap();
        assert!(r.ok && r.out.contains("\"instances\""), "{}", r.out);
        let p = probe(&s);
        assert_eq!(p.names, ["k"]);
        assert!(p.installed(), "{:?}", p.ls_error);
        assert_eq!(p.instance("k").map(|i| i["running"] == false), Some(true));
        // another version for it: the old one moves aside
        install(&s, Kind::Backend, "k", "1.0.0", "", &pk.join("t.zip"), &sha).unwrap();
        commit(&s, "k").unwrap();
        assert!(std::fs::read_dir(home.join("backends")).unwrap().flatten().any(|e| e.file_name().to_string_lossy().starts_with(".old.k.")));
        // a failed new instance leaves nothing; a removed one loses its backend
        install(&s, Kind::Backend, "n", "1.0.0", "", &pk.join("t.zip"), &sha).unwrap();
        discard(&s, "n", true);
        assert!(!home.join("backends/.next.n").exists());
        drop_backend(&s, "k");
        assert!(!home.join("backends/k").exists(), "no instance file: its backend goes");
        assert!(uninstall(&s).unwrap().ends_with("home"));
        assert!(!home.exists());
        let _ = std::fs::remove_dir_all(&root);
    }
}
