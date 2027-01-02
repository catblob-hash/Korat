//! A snapshot shared by the manager, CLI and installers. Browsing may use an
//! older snapshot during an outage. Installation always requires a fresh one.
use super::{get, index::{self, Index}};
use serde_json::Value;
use std::io::{Read, Write};
use std::path::Path;
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant, SystemTime};

const FRESH: Duration = Duration::from_secs(5 * 60);
const OFFLINE: Duration = Duration::from_secs(24 * 60 * 60);
const RETRY: Duration = Duration::from_secs(15);
const MAX: u64 = 16 << 20;

#[derive(Clone)]
struct Snapshot {
    index: Arc<Index>,
    checked: SystemTime,
    tag: String,
    data: Arc<[u8]>,
}

impl Snapshot {
    fn parse(data: &[u8], base: &str, custom: bool, tag: String) -> Result<Self, String> {
        if data.len() as u64 > MAX { return Err("oversized plugin catalogue".into()); }
        let mut index = Index::read(data, base, custom)?;
        index.check_identity(custom)?;
        Ok(Self { index: Arc::new(index), checked: SystemTime::now(), tag, data: Arc::from(data) })
    }

    fn within(&self, age: Duration) -> bool {
        self.checked.elapsed().is_ok_and(|elapsed| elapsed < age)
    }

    // Only the public catalogue is stored on disk. The first line holds the
    // CDN validator, followed by the verified JSON verbatim.
    fn load(path: &Path) -> Option<Self> {
        let file = std::fs::File::open(path).ok()?;
        let checked = file.metadata().ok()?.modified().ok()?;
        if checked.elapsed().ok()? >= OFFLINE { return None; }
        let mut bytes = Vec::new();
        file.take(MAX + 258).read_to_end(&mut bytes).ok()?;
        let (tag, data) = bytes.split_at(bytes.iter().position(|&b| b == b'\n')?);
        if tag.len() > 256 || tag.iter().any(u8::is_ascii_control) { return None; }
        let mut snapshot = Self::parse(&data[1..], "", false, std::str::from_utf8(tag).ok()?.to_owned()).ok()?;
        snapshot.checked = checked;
        Some(snapshot)
    }

    fn save(&self, path: &Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() { std::fs::create_dir_all(parent)?; }
        let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
        let mut file = std::fs::File::create_new(&tmp)?;
        let result = (|| {
            writeln!(file, "{}", self.tag)?;
            file.write_all(&self.data)?;
            drop(file);
            std::fs::rename(&tmp, path)
        })();
        if result.is_err() { let _ = std::fs::remove_file(tmp); }
        result
    }
}

// Reads by installed-list and loader code must never wait for a network call.
static LAST: RwLock<Option<Snapshot>> = RwLock::new(None);

fn snapshot() -> Option<Snapshot> {
    LAST.read().unwrap().clone().filter(|s| s.within(OFFLINE))
}

pub(super) fn cached() -> Option<Arc<Index>> {
    snapshot().map(|s| s.index)
}

fn request(url: &str, custom: bool, prev: Option<&Snapshot>) -> Result<Snapshot, String> {
    let tag = prev.filter(|_| custom || url == index::AT).map_or("", |s| s.tag.as_str());
    let reply = get::catalogue(url, MAX, tag).map_err(|e| format!("cannot read the table of plugins ({url}): {}", index::said(e)))?;
    let Some((data, mut tag)) = reply else {
        let mut saved = prev.cloned().ok_or("unexpected catalogue response")?;
        saved.checked = SystemTime::now();
        return Ok(saved);
    };
    if !custom && url != index::AT { tag.clear(); }
    let base = if custom { url.rsplit_once('/').map_or("", |b| b.0) } else { "" };
    let next = Snapshot::parse(&data, base, custom, tag)?;
    if !custom && prev.is_some_and(|p| p.index.updated > next.index.updated) {
        return Err("registry mirror has an older snapshot".into());
    }
    Ok(next)
}

fn fetch(refresh: bool, dir: Option<&Path>) -> Result<Snapshot, String> {
    let mut prev = snapshot();
    if let Some(at) = std::env::var("KORAT_PLUGINS_INDEX").ok().filter(|s| !s.trim().is_empty()) {
        if at.contains("://") {
            return request(&at, true, prev.as_ref());
        }
        let path = Path::new(&at);
        let mut data = Vec::new();
        std::fs::File::open(path).and_then(|file| file.take(MAX + 1).read_to_end(&mut data)).map_err(|e| format!("{at}: {e}"))?;
        return Snapshot::parse(&data, &path.parent().unwrap_or_else(|| Path::new(".")).to_string_lossy(), true, String::new());
    }
    let path = dir.map(|p| p.join(".catalogue-v2"));
    if prev.is_none() {
        prev = path.as_deref().and_then(Snapshot::load);
        if let Some(saved) = &prev {
            if !refresh && saved.within(FRESH) { return Ok(saved.clone()); }
            *LAST.write().unwrap() = prev.clone();
        }
    }
    // Usually one conditional CDN request suffices. A manual refresh compares
    // both copies, since an approved change can reach one before the other.
    let load = |url| request(url, false, prev.as_ref());
    let primary = load(index::AT);
    let winner = if refresh || primary.is_err() {
        match (primary, load(index::MIRROR)) {
            (Ok(a), Ok(b)) => Ok(if a.index.updated >= b.index.updated { a } else { b }),
            (a, b) => a.or(b),
        }
    } else { primary }?;
    if let Some(path) = path { let _ = winner.save(&path); }
    Ok(winner)
}

type Attempt = (Instant, Option<String>);
static REFRESH: tokio::sync::Mutex<Option<Attempt>> = tokio::sync::Mutex::const_new(None);

async fn resolve(force: bool, read_only: bool, dir: Option<&Path>) -> Result<(Arc<Index>, bool), String> {
    let started = Instant::now();
    let mut latest = REFRESH.lock().await;
    if let Some((finished, failure)) = latest.as_ref() {
        if *finished >= started || !force && finished.elapsed() < RETRY {
            if let Some(error) = failure {
                if let Some(index) = cached().filter(|_| read_only) { return Ok((index, true)); }
                return Err(error.clone());
            }
            if let Some(saved) = snapshot().filter(|s| s.within(FRESH)) { return Ok((saved.index, false)); }
        }
    }
    if !force && latest.as_ref().is_none_or(|(_, error)| error.is_none()) {
        if let Some(saved) = snapshot().filter(|s| s.within(FRESH)) { return Ok((saved.index, false)); }
    }
    let dir = dir.map(Path::to_owned);
    let result = tokio::task::spawn_blocking(move || fetch(force, dir.as_deref())).await.map_err(|e| e.to_string()).and_then(|r| r);
    *latest = Some((Instant::now(), result.as_ref().err().cloned()));
    match result {
        Ok(saved) => {
            let index = saved.index.clone();
            *LAST.write().unwrap() = Some(saved);
            Ok((index, false))
        }
        Err(error) => match cached().filter(|_| read_only) {
            Some(index) => Ok((index, true)),
            None => Err(error),
        },
    }
}

pub(super) async fn index_now(dir: Option<&Path>) -> Result<Arc<Index>, String> {
    resolve(false, false, dir).await.map(|(i, _)| i)
}

pub(super) async fn listing(compact: bool, refresh: bool, dir: Option<&Path>) -> Result<Value, String> {
    let (i, stale) = resolve(refresh, true, dir).await?;
    Ok(i.listing(compact, stale))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_expiration_and_corrupt_data() {
        let dir = std::env::temp_dir().join(format!("catalogue-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("catalogue");
        let saved = Snapshot::parse(include_bytes!("../../../plugins/catalog.json"), "", false, "\"revision\"".to_owned()).unwrap();
        saved.save(&path).unwrap();
        let loaded = Snapshot::load(&path).unwrap();
        assert!(loaded.within(FRESH));
        assert_eq!(loaded.tag, saved.tag);
        assert_eq!(loaded.index.updated, saved.index.updated);
        let file = std::fs::File::options().write(true).open(&path).unwrap();
        file.set_modified(SystemTime::now() - FRESH - RETRY).unwrap();
        assert!(!Snapshot::load(&path).unwrap().within(FRESH));
        file.set_modified(SystemTime::now() - OFFLINE - RETRY).unwrap();
        assert!(Snapshot::load(&path).is_none());
        drop(file);
        std::fs::write(&path, b"broken\n{}").unwrap();
        assert!(Snapshot::load(&path).is_none());
        std::fs::remove_dir_all(dir).unwrap();
    }
}
