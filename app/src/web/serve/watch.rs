//! What is in the data folder, and what changes in it, whoever changes it: the page is told, so that it knows its disk without asking.
//! In lines: `d<time> <folder>`, `f<time> <size> <file>`, `- <gone>`. A file whose kind is told only by what is in it says it: `<size>/<kind>`.

use std::fs::Metadata;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

/// When a file was written, in nanoseconds since 1970.
pub fn time_of(m: &Metadata) -> u64 {
    m.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos() as u64)
}

/// Files that are only on their way (`serve::write`), the owner's file, and names no line can hold.
fn told(path: &Path) -> Option<&str> {
    let name = path.file_name()?.to_str()?;
    (!name.starts_with(".korat-") && !name.starts_with("web-owner.json")).then(|| path.to_str()).flatten().filter(|p| !p.contains('\n'))
}

pub fn line_of(path: &Path) -> Option<String> {
    let name = told(path)?;
    Some(match std::fs::metadata(path) {
        Ok(m) if m.is_dir() => format!("d{} {name}", time_of(&m)),
        Ok(m) => {
            let within = path.extension().and_then(|e| e.to_str()).is_some_and(|e| ["ply", "json", "zip"].iter().any(|x| e.eq_ignore_ascii_case(x)));
            // (not the app's own: its settings, its workflows, the libraries)
            let kind = if within && path.components().any(|c| ["inputs", "outputs", "temp"].iter().any(|d| c.as_os_str() == *d)) { crate::outputs::kind_of_file(path) } else { None };
            format!("f{} {}{} {name}", time_of(&m), m.len(), kind.map(|k| format!("/{}", k.key())).unwrap_or_default())
        }
        Err(_) => format!("- {name}"),
    })
}

/// A folder and all that is in it, the folders before what is in them.
fn walk(dir: &Path, out: &mut Vec<String>, seen: &mut dyn FnMut(&Path)) {
    let Some(l) = line_of(dir) else { return };
    out.push(l);
    seen(dir);
    let mut deeper = Vec::new();
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = e.path();
        if e.file_type().is_ok_and(|t| t.is_dir()) {
            deeper.push(path);
        } else {
            out.extend(line_of(&path));
        }
    }
    deeper.iter().for_each(|d| walk(d, out, seen));
}

#[cfg(target_os = "linux")]
pub use linux::Watch;
#[cfg(not(target_os = "linux"))]
pub use looking::Watch;

#[cfg(target_os = "linux")]
mod linux {
    use std::collections::{BTreeSet, HashMap};
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    use super::*;

    /// The kernel tells (inotify): a watch a folder.
    pub struct Watch {
        root: PathBuf,
        fd: i32,
        folders: HashMap<i32, PathBuf>,
    }

    #[derive(Clone, Copy)]
    pub struct Handle(i32);

    impl Handle {
        /// Waits until something changed.
        pub fn wait(self) {
            let mut p = libc::pollfd { fd: self.0, events: libc::POLLIN, revents: 0 };
            // SAFETY: one entry, ours
            unsafe { libc::poll(&mut p, 1, 10_000) };
        }
    }

    const WHAT: u32 = libc::IN_CREATE | libc::IN_DELETE | libc::IN_MOVED_FROM | libc::IN_MOVED_TO | libc::IN_CLOSE_WRITE | libc::IN_ONLYDIR;

    impl Watch {
        pub fn new(root: &Path) -> Self {
            // SAFETY: a plain call
            let fd = unsafe { libc::inotify_init1(libc::IN_NONBLOCK | libc::IN_CLOEXEC) };
            let mut w = Self { root: root.to_owned(), fd, folders: HashMap::new() };
            w.all();
            w
        }

        pub fn handle(&self) -> Handle {
            Handle(self.fd)
        }

        fn watch(folders: &mut HashMap<i32, PathBuf>, fd: i32, dir: &Path) {
            let Ok(name) = CString::new(dir.as_os_str().as_bytes()) else { return };
            // SAFETY: a string that ends where it should
            let wd = unsafe { libc::inotify_add_watch(fd, name.as_ptr(), WHAT) };
            if wd >= 0 {
                folders.insert(wd, dir.to_owned());
            }
        }

        /// All there is.
        pub fn all(&mut self) -> String {
            let mut out = Vec::new();
            let (folders, fd) = (&mut self.folders, self.fd);
            walk(&self.root, &mut out, &mut |d| Self::watch(folders, fd, d));
            out.join("\n")
        }

        /// What changed since the last time.
        pub fn changed(&mut self) -> String {
            let mut paths: BTreeSet<PathBuf> = BTreeSet::new();
            let mut lost = false;
            let mut buf = vec![0u8; 64 << 10];
            loop {
                // SAFETY: as much as there is room for
                let n = unsafe { libc::read(self.fd, buf.as_mut_ptr().cast(), buf.len()) };
                if n <= 0 {
                    break;
                }
                let mut b = &buf[..n as usize];
                while b.len() >= 16 {
                    let word = |i: usize| u32::from_ne_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
                    let (wd, mask, len) = (word(0) as i32, word(4), word(12) as usize);
                    let name = &b[16..16 + len];
                    let name = &name[..name.iter().position(|c| *c == 0).unwrap_or(name.len())];
                    lost |= mask & libc::IN_Q_OVERFLOW != 0;
                    if mask & libc::IN_IGNORED != 0 {
                        self.folders.remove(&wd);
                    } else if let Some(dir) = self.folders.get(&wd).filter(|_| !name.is_empty()) {
                        paths.insert(dir.join(std::ffi::OsStr::from_bytes(name)));
                    }
                    b = &b[16 + len..];
                }
            }
            if lost {
                return self.all();
            }
            let mut out = Vec::new();
            for p in paths {
                if p.is_dir() {
                    // (one that was moved here has its things in it already)
                    let (folders, fd) = (&mut self.folders, self.fd);
                    walk(&p, &mut out, &mut |d| Self::watch(folders, fd, d));
                } else {
                    // (a folder that is gone from here is watched under a name it no longer has)
                    let fd = self.fd;
                    self.folders.retain(|wd, d| {
                        let stays = !d.starts_with(&p);
                        if !stays {
                            // SAFETY: a plain call
                            unsafe { libc::inotify_rm_watch(fd, *wd) };
                        }
                        stays
                    });
                    out.extend(line_of(&p));
                }
            }
            out.join("\n")
        }
    }
}

#[cfg(not(target_os = "linux"))]
mod looking {
    use std::collections::BTreeMap;

    use super::*;

    /// It is looked at, twice a second.
    pub struct Watch {
        root: PathBuf,
        /// By path, its line.
        known: BTreeMap<String, String>,
    }

    pub struct Handle;

    impl Handle {
        pub fn wait(self) {
            std::thread::sleep(std::time::Duration::from_millis(460));
        }
    }

    impl Watch {
        pub fn new(root: &Path) -> Self {
            let mut w = Self { root: root.to_owned(), known: BTreeMap::new() };
            w.changed();
            w
        }

        pub fn handle(&self) -> Handle {
            Handle
        }

        fn look(&self) -> Vec<String> {
            let mut out = Vec::new();
            walk(&self.root, &mut out, &mut |_| {});
            out
        }

        pub fn all(&mut self) -> String {
            self.look().join("\n")
        }

        pub fn changed(&mut self) -> String {
            let path = |l: &str| l.splitn(if l.starts_with('d') { 2 } else { 3 }, ' ').last().unwrap_or("").to_owned();
            let lines = self.look();
            let now: BTreeMap<String, String> = lines.iter().map(|l| (path(l), l.clone())).collect();
            let gone = self.known.keys().filter(|p| !now.contains_key(*p)).map(|p| format!("- {p}"));
            let new = lines.iter().filter(|l| self.known.get(&path(l)) != Some(l)).cloned();
            let out: Vec<String> = gone.chain(new).collect();
            self.known = now;
            out.join("\n")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_changes_is_told() {
        let dir = std::env::temp_dir().join(format!("korat-watch-{:x}", fastrand::u64(..)));
        std::fs::create_dir_all(dir.join("a/b")).unwrap();
        std::fs::write(dir.join("a/b/1.txt"), "one").unwrap();
        let mut w = Watch::new(&dir);
        let all = w.all();
        let at = |p: &str| dir.join(p).display().to_string();
        assert!(all.contains(&format!(" 3 {}", at("a/b/1.txt"))) && all.lines().any(|l| l.starts_with('d') && l.ends_with(&at("a"))), "{all}");
        w.changed();
        assert_eq!(w.changed(), "", "nothing happened");
        // a file on its way is not spoken of, one written is; a folder that moves takes what is in it along
        std::fs::write(dir.join(".korat-1.part"), "x").unwrap();
        std::fs::write(dir.join("a/2.txt"), "two!").unwrap();
        std::fs::rename(dir.join("a/b"), dir.join("c")).unwrap();
        let now = w.changed();
        assert!(now.contains(&format!(" 4 {}", at("a/2.txt"))) && now.contains(&format!("- {}", at("a/b"))) && now.contains(&format!(" 3 {}", at("c/1.txt"))) && !now.contains(".part"), "{now}");
        // in its new place it is watched as before
        std::fs::write(dir.join("c/1.txt"), "longer").unwrap();
        assert!(w.changed().contains(&format!(" 6 {}", at("c/1.txt"))));
        std::fs::remove_dir_all(dir.join("c")).unwrap();
        assert!(w.changed().contains(&format!("- {}", at("c"))));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
