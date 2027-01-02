//! Updating this app from inside it. The release index (releases.rs) says when a newer app is out for this computer;
//! the button in the settings downloads it into `<data>/updates`, checks it against the index's SHA-256 and gets it ready;
//! restarting puts it in the place of the running app and opens it.
//!
//! macOS: the release is a DMG holding Korat.app. It is mounted out of sight, the app in it checked (a valid
//! signature, by the developer that signed the running one, of the same identifier) and copied beside the running
//! bundle; restarting swaps the two folders and opens the bundle again. Where the bundle cannot be replaced (run from
//! the disk image or a read-only folder, or not from a bundle at all) the DMG opens in the Finder instead.
//!
//! Windows: the release is the installer (scripts/korat-installer.nsi). Restarting leaves and runs it silently
//! (`/S /RELAUNCH`): it waits for this program to close, installs over it and opens the new one.
//!
//! Elsewhere there is no app release yet; a file the index does have opens the way the system opens it.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use fluent::el::repaint;

use crate::app::App;
use crate::releases::{self, AppUpdate};

#[derive(Default)]
pub struct Update {
    pub state: State,
    /// `--update`: a newer release is taken as soon as the index is read, and restarted into.
    pub auto: bool,
    /// The app is to leave: the shell closes the window, then `relaunch` opens the new app.
    pub leaving: bool,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub enum State {
    #[default]
    Idle,
    Downloading {
        version: String,
        got: u64,
        total: u64,
    },
    /// Downloaded, checked and ready to go in: restarting does the rest.
    Ready {
        version: String,
        staged: Staged,
    },
    /// Going in; the app leaves when it has.
    Applying {
        version: String,
    },
    Failed(String),
}

/// A release as it waits for the restart (each kind is made on its own system).
#[allow(dead_code)]
#[derive(Clone, Debug, PartialEq)]
pub enum Staged {
    /// macOS: the new bundle, copied beside the running one (`bundle`)
    Bundle { new: PathBuf, bundle: PathBuf },
    /// Windows: the installer
    Installer(PathBuf),
}

/// What opens the new app once this one has left.
enum Relaunch {
    Bundle(PathBuf),
    Installer(PathBuf),
}

static RELAUNCH: Mutex<Option<Relaunch>> = Mutex::new(None);

/// The newer app the index has for this computer.
pub fn offered(app: &App) -> Option<AppUpdate> {
    app.releases.as_ref()?.as_ref().ok().and_then(releases::app_update)
}

/// The index was read: with `--update`, a newer release is taken at once.
pub fn index_read(app: &mut App) {
    if app.update.auto && app.update.state == State::Idle {
        start(app);
    }
}

/// Downloads the newer release and gets it ready (the home bar's button).
pub fn start(app: &mut App) {
    if !matches!(app.update.state, State::Idle | State::Failed(_)) {
        return;
    }
    let Some(up) = offered(app) else { return };
    let version = up.release.version.clone();
    app.update.state = State::Downloading { version: version.clone(), got: 0, total: up.file.bytes };
    let dir = app.data_dir.join("updates");
    app.spawn(move |task| {
        let progress = {
            let (task, version) = (task.clone(), version.clone());
            let mut told = std::time::Instant::now();
            move |got: u64, total: u64| {
                // (ten times a second is plenty for a percentage)
                if told.elapsed().as_millis() < 100 && got < total {
                    return;
                }
                told = std::time::Instant::now();
                let version = version.clone();
                task.post(move |app| {
                    if matches!(&app.update.state, State::Downloading { version: v, .. } if *v == version) {
                        app.update.state = State::Downloading { version, got, total };
                        repaint();
                    }
                });
            }
        };
        let result = fetch(&up, &dir, progress).and_then(|file| stage(&file, &dir));
        task.post(move |app| match result {
            Ok(Some(staged)) => {
                app.update.state = State::Ready { version, staged };
                if app.update.auto {
                    restart(app);
                }
                repaint();
            }
            // (nothing to restart into: the download is open for the user to install)
            Ok(None) => {
                app.update.state = State::Idle;
                repaint();
            }
            Err(e) => failed(app, e),
        });
    });
    repaint();
}

/// Puts the release that is ready in the app's place and leaves; the new app opens (the home bar's button).
pub fn restart(app: &mut App) {
    let State::Ready { version, staged } = app.update.state.clone() else { return };
    app.update.state = State::Applying { version };
    match staged {
        Staged::Installer(exe) => leave(app, Relaunch::Installer(exe)),
        Staged::Bundle { new, bundle } => app.spawn(move |task| {
            let swapped = swap(&new, &bundle);
            task.post(move |app| match swapped {
                Ok(()) => leave(app, Relaunch::Bundle(bundle)),
                Err(e) => failed(app, e),
            });
        }),
    }
    repaint();
}

/// The update did not go in: the home bar says so (and, asked for by `--update`, the command line).
fn failed(app: &mut App, error: String) {
    if app.update.auto {
        eprintln!("{}", crate::i18n::tr(&error));
    }
    app.update.state = State::Failed(error);
    repaint();
}

fn leave(app: &mut App, how: Relaunch) {
    *RELAUNCH.lock().unwrap_or_else(|p| p.into_inner()) = Some(how);
    app.update.leaving = true;
    repaint();
}

/// Opens the new app, when `restart` set one up. The shell's last act: the window is closed, the open instance stopped.
pub fn relaunch() {
    let Some(how) = RELAUNCH.lock().unwrap_or_else(|p| p.into_inner()).take() else { return };
    match how {
        // (-n: this process still counts as the app running, for the moment it has left)
        Relaunch::Bundle(bundle) => {
            let _ = crate::proc::command("open").arg("-n").arg(bundle).spawn();
        }
        Relaunch::Installer(exe) => run_installer(&exe),
    }
}

/// What earlier updates left: the downloads, and on macOS the folders beside the bundle. At start.
pub fn clean(data_dir: &Path) {
    let _ = std::fs::remove_dir_all(data_dir.join("updates"));
    #[cfg(target_os = "macos")]
    if let Some(bundle) = bundle() {
        for kind in ["update", "old"] {
            let _ = std::fs::remove_dir_all(beside(&bundle, kind));
        }
    }
}

/// The release's file in `dir`, whole and as the index describes it: downloaded (or, for an index that is a file,
/// copied), unless it is there already.
pub fn fetch(up: &AppUpdate, dir: &Path, progress: impl FnMut(u64, u64)) -> Result<PathBuf, String> {
    let to = dir.join(&up.file.name);
    let want = up.file.sha256.to_ascii_lowercase();
    if to.is_file() && sha256_of(&to).is_ok_and(|have| have == want) {
        return Ok(to);
    }
    let have = if up.at.starts_with("https://") || up.at.starts_with("http://") {
        crate::net::download(&up.at, &to, progress).map_err(|e| format!("下载 {} 失败：{e}", up.file.name))?
    } else {
        std::fs::create_dir_all(dir).and_then(|_| std::fs::copy(&up.at, &to)).map_err(|e| format!("下载 {} 失败：{e}", up.file.name))?;
        sha256_of(&to)?
    };
    if have != want {
        let _ = std::fs::remove_file(&to);
        return Err(format!("{} 和版本列表里的校验和对不上", up.file.name));
    }
    Ok(to)
}

fn sha256_of(path: &Path) -> Result<String, String> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let mut f = std::fs::File::open(path).map_err(|e| format!("{}：{e}", path.display()))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 18];
    loop {
        let n = f.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

// ---------------------------------------------------------------- macOS

/// The app's bundle (…/Korat.app), when this program is the one inside a bundle.
#[cfg(target_os = "macos")]
fn bundle() -> Option<PathBuf> {
    bundle_of(&std::env::current_exe().ok()?.canonicalize().ok()?)
}

/// `…/X.app` of `…/X.app/Contents/MacOS/program`.
#[cfg(any(target_os = "macos", test))]
fn bundle_of(exe: &Path) -> Option<PathBuf> {
    let macos = exe.parent()?;
    let contents = macos.parent()?;
    let bundle = contents.parent()?;
    let named = |p: &Path, name: &str| p.file_name().is_some_and(|n| n == name);
    (named(macos, "MacOS") && named(contents, "Contents") && bundle.extension().is_some_and(|e| e == "app")).then(|| bundle.to_owned())
}

/// A folder beside the bundle, out of the Finder's sight: `.Korat.update.app` (the new one, waiting), `.Korat.old.app`
/// (the one replaced, until it is deleted).
#[cfg(any(target_os = "macos", test))]
fn beside(bundle: &Path, kind: &str) -> PathBuf {
    let stem = bundle.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    bundle.with_file_name(format!(".{stem}.{kind}.app"))
}

/// The app of a DMG copied beside the running bundle, checked. `None`: the bundle cannot be replaced, and the DMG is
/// open in the Finder for the user to install.
#[cfg(target_os = "macos")]
fn stage(dmg: &Path, dir: &Path) -> Result<Option<Staged>, String> {
    let Some(bundle) = bundle() else {
        crate::proc::open(dmg);
        return Ok(None);
    };
    match with_dmg(dmg, dir, |app| stage_from(app, &bundle)) {
        Ok(new) => Ok(Some(Staged::Bundle { new, bundle })),
        Err(Stage::NoRoom) => {
            crate::proc::open(dmg);
            Ok(None)
        }
        Err(Stage::Bad(e)) => Err(e),
    }
}

/// What `take` makes of the app in a DMG, which is mounted under `dir` meanwhile, out of sight.
#[cfg(target_os = "macos")]
pub fn with_dmg<T, E: From<String>>(dmg: &Path, dir: &Path, take: impl FnOnce(&Path) -> Result<T, E>) -> Result<T, E> {
    let mount = dir.join("mount");
    // (one left mounted by a try that did not finish)
    let _ = crate::proc::command("hdiutil").arg("detach").arg(&mount).arg("-force").output();
    std::fs::create_dir_all(&mount).map_err(|e| format!("{}：{e}", mount.display()))?;
    // (-noverify: the whole file was just checked against the index)
    let attached = crate::proc::command("hdiutil").args(["attach", "-nobrowse", "-readonly", "-noautoopen", "-noverify", "-mountpoint"]).arg(&mount).arg(dmg).output();
    match attached {
        Ok(o) if o.status.success() => {}
        Ok(o) => return Err(format!("打不开 {}：{}", file_name(dmg), String::from_utf8_lossy(&o.stderr).trim()).into()),
        Err(e) => return Err(format!("打不开 {}：{e}", file_name(dmg)).into()),
    }
    let is_app = |p: &PathBuf| p.extension().is_some_and(|e| e == "app") && p.join("Contents/MacOS").is_dir();
    let found = std::fs::read_dir(&mount).ok().and_then(|d| d.filter_map(|e| e.ok()).map(|e| e.path()).find(is_app));
    let taken = found.ok_or_else(|| E::from("安装包里没有 app".to_owned())).and_then(|app| take(&app));
    let _ = crate::proc::command("hdiutil").arg("detach").arg(&mount).arg("-force").output();
    let _ = std::fs::remove_dir(&mount);
    taken
}

#[cfg(target_os = "macos")]
enum Stage {
    /// Nothing can be written beside the bundle.
    NoRoom,
    Bad(String),
}

#[cfg(target_os = "macos")]
impl From<String> for Stage {
    fn from(e: String) -> Stage {
        Stage::Bad(e)
    }
}

#[cfg(target_os = "macos")]
fn stage_from(app: &Path, bundle: &Path) -> Result<PathBuf, Stage> {
    check_signature(app, bundle).map_err(Stage::Bad)?;
    let new = beside(bundle, "update");
    let _ = std::fs::remove_dir_all(&new);
    // (ditto keeps what a bundle is made of: symlinks, extended attributes, the signature's files)
    let copied = crate::proc::command("ditto").arg(app).arg(&new).output();
    if !copied.is_ok_and(|o| o.status.success()) {
        let _ = std::fs::remove_dir_all(&new);
        return Err(Stage::NoRoom);
    }
    // (the copy is what goes in: it is checked too)
    check_signature(&new, bundle).map_err(|e| {
        let _ = std::fs::remove_dir_all(&new);
        Stage::Bad(e)
    })?;
    Ok(new)
}

/// A new bundle is validly signed, and by whoever signed the running one, as the same app (a running bundle without a
/// developer's signature, a local build, has nobody to compare with).
#[cfg(target_os = "macos")]
fn check_signature(new: &Path, running: &Path) -> Result<(), String> {
    check_signed(new, running, None)
}

#[cfg(target_os = "macos")]
fn check_signed(new: &Path, running: &Path, other: Option<&str>) -> Result<(), String> {
    let valid = crate::proc::command("codesign").args(["--verify", "--deep", "--strict"]).arg(new).output();
    if !valid.is_ok_and(|o| o.status.success()) {
        return Err("新版本的签名不对".into());
    }
    let signed = |p: &Path| crate::proc::command("codesign").arg("-dv").arg(p).output().ok().map(|o| signer(&String::from_utf8_lossy(&o.stderr)));
    let Some((identifier, Some(team))) = signed(running) else { return Ok(()) };
    if signed(new) != Some((other.map(str::to_owned).unwrap_or(identifier), Some(team))) {
        return Err("新版本不是同一个开发者签的".into());
    }
    Ok(())
}

/// The identifier and the team of `codesign -dv`'s words (no team: signed by no developer).
#[cfg(any(target_os = "macos", test))]
fn signer(described: &str) -> (String, Option<String>) {
    let field = |name: &str| described.lines().find_map(|l| l.strip_prefix(name)).map(|v| v.trim().to_owned());
    (field("Identifier=").unwrap_or_default(), field("TeamIdentifier=").filter(|t| !t.is_empty() && t != "not set"))
}

/// The new bundle into the running one's place; the old one moves aside and is deleted.
#[cfg(target_os = "macos")]
fn swap(new: &Path, bundle: &Path) -> Result<(), String> {
    let old = beside(bundle, "old");
    let _ = std::fs::remove_dir_all(&old);
    std::fs::rename(bundle, &old).map_err(|e| format!("换不进新版本：{e}"))?;
    if let Err(e) = std::fs::rename(new, bundle) {
        let _ = std::fs::rename(&old, bundle);
        return Err(format!("换不进新版本：{e}"));
    }
    let _ = std::fs::remove_dir_all(&old);
    Ok(())
}

#[cfg(target_os = "macos")]
fn file_name(p: &Path) -> String {
    p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

// ---------------------------------------------------------------- Windows

/// The installer waits for the restart as it is.
#[cfg(windows)]
fn stage(installer: &Path, _dir: &Path) -> Result<Option<Staged>, String> {
    Ok(Some(Staged::Installer(installer.to_owned())))
}

/// Runs the installer silently; it waits for this program to close, installs and opens the new one. Into this
/// program's folder when the installer made it (its uninstaller is there), else where the installer puts the app.
#[cfg(windows)]
fn run_installer(exe: &Path) {
    use std::os::windows::process::CommandExt;
    let mut c = std::process::Command::new(exe);
    c.args(["/S", "/RELAUNCH"]);
    let here = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_owned));
    if let Some(dir) = here.filter(|d| d.join("uninstall.exe").is_file()) {
        // (NSIS: /D= comes last and takes the rest of the line, spaces and all, unquoted)
        c.raw_arg(format!("/D={}", dir.display()));
    }
    let _ = c.spawn();
}

#[cfg(not(windows))]
fn run_installer(_exe: &Path) {}

#[cfg(not(target_os = "macos"))]
fn swap(_new: &Path, _bundle: &Path) -> Result<(), String> {
    Ok(())
}

// ---------------------------------------------------------------- elsewhere

/// No way to put it in from here: it opens the way the system opens it.
#[cfg(not(any(target_os = "macos", windows)))]
fn stage(file: &Path, _dir: &Path) -> Result<Option<Staged>, String> {
    crate::proc::open(file);
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bundle_of_a_program() {
        assert_eq!(bundle_of(Path::new("/Applications/Korat.app/Contents/MacOS/korat")), Some(PathBuf::from("/Applications/Korat.app")));
        // a build run from its target folder, a program in a folder that only looks like a bundle
        assert_eq!(bundle_of(Path::new("/src/app/target/release/korat")), None);
        assert_eq!(bundle_of(Path::new("/x/Korat.app/Contents/Resources/korat")), None);
        assert_eq!(bundle_of(Path::new("/x/Korat/Contents/MacOS/korat")), None);
        let b = PathBuf::from("/Users/u/Apps/Korat 2.app");
        assert_eq!((beside(&b, "update"), beside(&b, "old")), (PathBuf::from("/Users/u/Apps/.Korat 2.update.app"), PathBuf::from("/Users/u/Apps/.Korat 2.old.app")));
    }

    #[test]
    fn who_signed_a_bundle() {
        let dev = "Executable=/Applications/Korat.app/Contents/MacOS/korat\nIdentifier=dev.mewrk.korat\nFormat=app bundle with Mach-O thin (arm64)\nTeamIdentifier=ABCDE12345\nSealed Resources version=2 rules=13 files=4\n";
        assert_eq!(signer(dev), ("dev.mewrk.korat".to_owned(), Some("ABCDE12345".to_owned())));
        let adhoc = "Identifier=korat-5555\nSignature=adhoc\nTeamIdentifier=not set\n";
        assert_eq!(signer(adhoc), ("korat-5555".to_owned(), None));
        assert_eq!(signer("/x/Korat.app: code object is not signed at all\n"), (String::new(), None));
    }

    #[test]
    fn a_download_is_checked_against_the_index() {
        let dir = std::env::temp_dir().join(format!("korat-update-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("src")).unwrap();
        let src = dir.join("src/Korat-9.9.9-test.dmg");
        std::fs::write(&src, b"not really a disk image").unwrap();
        let sha = sha256_of(&src).unwrap();
        let file = |sha256: &str| releases::File { name: "Korat-9.9.9-test.dmg".into(), sha256: sha256.into(), bytes: 23, ..Default::default() };
        let up = |sha256: &str| AppUpdate { release: releases::Release { version: "9.9.9".into(), ..Default::default() }, file: file(sha256), at: src.display().to_string() };
        let to = dir.join("updates");
        // (the index may write its sums in capitals)
        let got = fetch(&up(&sha.to_ascii_uppercase()), &to, |_, _| {}).unwrap();
        assert_eq!(std::fs::read(&got).unwrap(), b"not really a disk image");
        // there already: not fetched again (the source is gone)
        std::fs::remove_file(&src).unwrap();
        assert_eq!(fetch(&up(&sha), &to, |_, _| {}).unwrap(), got);
        // another file than the index says: refused, and not kept
        std::fs::write(&src, b"something else").unwrap();
        std::fs::remove_file(&got).unwrap();
        assert!(fetch(&up(&sha), &to, |_, _| {}).is_err());
        assert!(!got.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
