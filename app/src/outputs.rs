//! The folders of what is made, on this machine, as ComfyUI keeps them: Save writes `outputs/<prefix>_00001_.png` (the
//! number one past the highest of that prefix; the prefix may name subfolders), what a node only shows (VAE Decode's
//! pictures, Preview) goes to `temp/`, which is emptied when the app starts. The backend keeps nothing: every picture
//! and video it makes is fetched here.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// This process's part of `temp/` (another copy of the app running keeps its own).
pub fn temp_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("temp").join(std::process::id().to_string())
}

/// Empties `temp/` of what no running copy of the app uses: at start.
pub fn clear_temp(data_dir: &Path) {
    let root = data_dir.join("temp");
    let Ok(rd) = std::fs::read_dir(&root) else { return };
    for e in rd.flatten() {
        let path = e.path();
        let alive = e.file_name().to_str().and_then(|s| s.parse::<u32>().ok()).is_some_and(|pid| pid != std::process::id() && running(pid));
        if alive {
            continue;
        }
        let _ = if path.is_dir() { std::fs::remove_dir_all(&path) } else { std::fs::remove_file(&path) };
    }
}

#[cfg(unix)]
fn running(pid: u32) -> bool {
    // SAFETY: signal 0 only asks whether the process exists.
    let r = unsafe { libc::kill(pid as libc::pid_t, 0) };
    r == 0 || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

#[cfg(windows)]
fn running(pid: u32) -> bool {
    crate::win::alive(pid)
}

#[cfg(not(any(unix, windows)))]
fn running(_pid: u32) -> bool {
    false
}

/// A part of a path as a file name may have it (any letters; no separators, no characters a disk refuses).
pub fn clean_part(s: &str) -> String {
    s.trim().chars().map(|c| if c.is_control() || matches!(c, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|') { '_' } else { c }).collect()
}

/// A path under a folder from `a/b/c` (no way out of the folder).
pub fn under(dir: &Path, rel: &str) -> PathBuf {
    rel.split(['/', '\\']).map(str::trim).filter(|p| !p.is_empty() && *p != "." && *p != "..").fold(dir.to_path_buf(), |d, p| d.join(clean_part(p)))
}

/// A prefix as files take it: its folders and its name, each part made safe ("" = Korat).
fn split_prefix(prefix: &str) -> (Vec<String>, String) {
    let mut parts: Vec<String> = prefix.split(['/', '\\']).map(str::trim).filter(|p| !p.is_empty() && *p != "." && *p != "..").map(clean_part).collect();
    let name = parts.pop().filter(|n| !n.is_empty()).unwrap_or_else(|| "Korat".into());
    (parts, name)
}

/// The number in `<name>_00042_.<ext>`.
fn counter_of(file: &str, name: &str) -> Option<u64> {
    let rest = file.strip_prefix(name)?.strip_prefix('_')?;
    let (digits, tail) = rest.split_once('_')?;
    (digits.len() >= 5 && digits.bytes().all(|b| b.is_ascii_digit()) && tail.starts_with('.')).then(|| digits.parse().ok()).flatten()
}

/// Where Save writes its next file of `prefix` with extension `ext`: `outputs/<folders>/<name>_<n>_.<ext>`, `n` one past
/// the highest of that name there (ComfyUI's numbering).
pub fn next_output(outputs: &Path, prefix: &str, ext: &str) -> PathBuf {
    let (folders, name) = split_prefix(prefix);
    let dir = folders.iter().fold(outputs.to_path_buf(), |d, f| d.join(f));
    let _ = std::fs::create_dir_all(&dir);
    let top = std::fs::read_dir(&dir).map(|rd| rd.flatten().filter_map(|e| counter_of(&e.file_name().to_string_lossy(), &name)).max().unwrap_or(0)).unwrap_or(0);
    // (two saves in one run each take their own number)
    let mut n = top + 1;
    loop {
        let path = dir.join(format!("{name}_{n:05}_.{ext}"));
        if !path.exists() {
            return path;
        }
        n += 1;
    }
}

static GENERATION: AtomicU64 = AtomicU64::new(0);

/// The app wrote or removed a file of the outputs or inputs folder (lists of them are read again).
pub fn touch() {
    GENERATION.fetch_add(1, Ordering::Relaxed);
}

/// How many times [`touch`] was called.
pub fn generation() -> u64 {
    GENERATION.load(Ordering::Relaxed)
}

/// Where something only shown goes: `temp/<pid>/korat_temp_<tag>_<n>_.<ext>`.
pub fn next_temp(temp: &Path, ext: &str) -> PathBuf {
    static TAG: OnceLock<String> = OnceLock::new();
    static N: AtomicU64 = AtomicU64::new(0);
    let tag = TAG.get_or_init(|| (0..5).map(|_| fastrand::lowercase()).collect());
    let _ = std::fs::create_dir_all(temp);
    let n = N.fetch_add(1, Ordering::Relaxed) + 1;
    temp.join(format!("korat_temp_{tag}_{n:05}_.{ext}"))
}

/// Moves a file to the system's trash (the user's own: macOS ~/.Trash, the Windows Recycle Bin, the XDG trash).
pub fn to_trash(path: &Path) -> Result<(), String> {
    #[cfg(windows)]
    return crate::win::recycle(path);
    #[allow(unreachable_code)]
    let name = path.file_name().ok_or("没有文件名")?.to_string_lossy().into_owned();
    let home = std::env::var_os("HOME").map(PathBuf::from);
    let (bin, info) = if cfg!(target_os = "macos") {
        (home.map(|h| h.join(".Trash")).ok_or("找不到废纸篓")?, None)
    } else if cfg!(windows) {
        (path.parent().map(|p| p.join(".trash")).ok_or("找不到所在的文件夹")?, None)
    } else {
        let base = std::env::var_os("XDG_DATA_HOME").map(PathBuf::from).or(home.map(|h| h.join(".local/share"))).ok_or("找不到回收站")?.join("Trash");
        (base.join("files"), Some(base.join("info")))
    };
    std::fs::create_dir_all(&bin).map_err(|e| e.to_string())?;
    let (stem, ext) = match name.rsplit_once('.') {
        Some((s, e)) if !s.is_empty() => (s.to_owned(), format!(".{e}")),
        _ => (name.clone(), String::new()),
    };
    let mut to = bin.join(&name);
    let mut k = 2;
    while to.exists() {
        to = bin.join(format!("{stem} {k}{ext}"));
        k += 1;
    }
    std::fs::rename(path, &to).or_else(|_| std::fs::copy(path, &to).and_then(|_| std::fs::remove_file(path))).map_err(|e| e.to_string())?;
    if let (Some(info), Some(file)) = (info, to.file_name()) {
        let _ = std::fs::create_dir_all(&info);
        let _ = std::fs::write(info.join(format!("{}.trashinfo", file.to_string_lossy())), format!("[Trash Info]\nPath={}\nDeletionDate={}\n", path.display(), crate::jobs::timestamp()));
    }
    Ok(())
}

/// A file of the outputs or inputs folder, for the assets panel and the loaders' picker.
#[derive(Clone, Debug, PartialEq)]
pub struct Asset {
    pub path: PathBuf,
    /// As a loader names it: `name` (inputs), `sub/name [output]` (outputs).
    pub value: String,
    /// What is shown under it.
    pub name: String,
    pub video: bool,
    pub audio: bool,
    pub modified: std::time::SystemTime,
}

/// The pictures, videos and audio of a folder (its subfolders too, a few levels), newest first. `output`: named as
/// a loader reads the outputs folder.
pub fn assets(dir: &Path, output: bool) -> Vec<Asset> {
    const IMAGE: &[&str] = &["png", "jpg", "jpeg", "webp", "bmp", "gif"];
    const VIDEO: &[&str] = &["mp4", "mov", "webm", "mkv", "avi", "m4v"];
    const AUDIO: &[&str] = &["wav", "mp3", "flac", "m4a", "aac", "ogg", "opus"];
    let mut found = Vec::new();
    let mut stack = vec![(dir.to_path_buf(), String::new(), 0)];
    while let Some((d, rel, depth)) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            if name.starts_with('.') || name.starts_with("mask_") {
                continue;
            }
            let path = e.path();
            let sub = if rel.is_empty() { name.clone() } else { format!("{rel}/{name}") };
            let Ok(t) = e.file_type() else { continue };
            if t.is_dir() {
                if depth < 3 {
                    stack.push((path, sub, depth + 1));
                }
                continue;
            }
            let ext = path.extension().and_then(|x| x.to_str()).map(str::to_ascii_lowercase).unwrap_or_default();
            let (video, audio) = (VIDEO.contains(&ext.as_str()), AUDIO.contains(&ext.as_str()));
            if !video && !audio && !IMAGE.contains(&ext.as_str()) {
                continue;
            }
            let modified = e.metadata().and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH);
            let value = if output { format!("{sub}{}", crate::graph::OUTPUT_MARK) } else { sub.clone() };
            found.push(Asset { path, value, name: sub, video, audio, modified });
        }
    }
    found.sort_by(|a, b| b.modified.cmp(&a.modified).then(a.name.cmp(&b.name)));
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_go_on_from_the_highest() {
        let dir = std::env::temp_dir().join(format!("korat-out-{}", fastrand::u64(..)));
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(next_output(&dir, "Korat", "png").file_name().unwrap(), "Korat_00001_.png");
        std::fs::write(dir.join("Korat_00007_.png"), b"x").unwrap();
        std::fs::write(dir.join("Korat_00003_.png"), b"x").unwrap();
        std::fs::write(dir.join("Other_00099_.png"), b"x").unwrap();
        assert_eq!(next_output(&dir, "Korat", "png").file_name().unwrap(), "Korat_00008_.png");
        assert_eq!(next_output(&dir, "Other", "png").file_name().unwrap(), "Other_00100_.png");
        let sub = next_output(&dir, "人像/猫", "png");
        assert_eq!((sub.parent().unwrap().file_name().unwrap().to_str().unwrap(), sub.file_name().unwrap().to_str().unwrap()), ("人像", "猫_00001_.png"));
        assert_eq!(under(&dir, "人像/../猫_00001_.png"), dir.join("人像").join("猫_00001_.png"));
        assert_eq!(next_output(&dir, "../x", "txt").parent().unwrap(), dir);
        let t = next_temp(&dir.join("t"), "png");
        assert!(t.file_name().unwrap().to_string_lossy().starts_with("korat_temp_"));
        let list = assets(&dir, true);
        assert!(list.iter().any(|a| a.value == "Korat_00007_.png [output]"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
