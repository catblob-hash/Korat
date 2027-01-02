//! Immutable catalog assets. Only a visible preview or an open README starts work.
use crate::app::App;
use fluent::ImageId;
use std::cell::RefCell;
use std::collections::HashMap;
use std::io::Read;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const MEMORY: usize = 36;
const CONCURRENCY: usize = 3;
const SOURCES: [&str; 3] = [
    "https://getkorat.com/catalog",
    "https://korat-org.github.io/Korat/catalog",
    "https://raw.githubusercontent.com/korat-org/Korat/main/docs/catalog",
];
static PREFERRED: Mutex<usize> = Mutex::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Kind {
    Photo,
    Avatar,
    Text,
}

impl Kind {
    fn limit(self) -> usize {
        match self {
            Self::Photo | Self::Avatar => 36 << 10,
            Self::Text => 16 << 10,
        }
    }
    fn filename(self, hash: &str) -> Option<String> {
        if hash.len() != 64 || !hash.bytes().all(|c| c.is_ascii_hexdigit()) {
            return None;
        }
        let ext = match self {
            Self::Photo | Self::Avatar => "webp",
            Self::Text => "txt",
        };
        Some(format!("{hash}.{ext}"))
    }
}

enum Item {
    Loading,
    Photo(ImageId),
    Text(Arc<str>),
    Failed,
}
impl Drop for Item {
    fn drop(&mut self) {
        if let Self::Photo(id) = self {
            fluent::release_image(*id);
        }
    }
}

#[derive(Default)]
pub struct Cache {
    entries: RefCell<HashMap<(Kind, String), (Instant, Item)>>,
}

enum Response {
    Pixels(Vec<u8>, u32, u32),
    Document(String),
}

fn decode(kind: Kind, bytes: Vec<u8>) -> Option<Response> {
    match kind {
        Kind::Text => String::from_utf8(bytes).ok().map(Response::Document),
        Kind::Photo | Kind::Avatar => {
            let format = image::ImageFormat::WebP;
            let reader = image::ImageReader::with_format(std::io::Cursor::new(&bytes), format);
            let (w, h) = reader.into_dimensions().ok()?;
            if (w, h) != if kind == Kind::Avatar { (128, 128) } else { (600, 210) } {
                return None;
            }
            let photo = image::load_from_memory_with_format(&bytes, format).ok()?;
            Some(Response::Pixels(photo.into_rgba8().into_raw(), w, h))
        }
    }
}

fn cached(dir: &Path, file: &str, hash: &str, limit: usize) -> Option<Vec<u8>> {
    let mut bytes = Vec::new();
    std::fs::File::open(dir.join(file)).ok()?.take(limit as u64 + 1).read_to_end(&mut bytes).ok()?;
    (bytes.len() <= limit && korat_plugin_host::id_of(&bytes) == hash).then_some(bytes)
}

fn save(dir: &Path, file: &str, data: &[u8]) -> std::io::Result<()> {
    use std::fs;
    fs::create_dir_all(dir)?;
    let tmp = dir.join(format!("{}.{}.part", file, std::process::id()));
    fs::write(&tmp, data)?;
    if let Err(e) = fs::rename(&tmp, dir.join(file)) {
        let _ = fs::remove_file(tmp);
        return Err(e);
    }
    // Sweep occasionally, never while drawing a frame.
    static WRITES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    if WRITES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 64 != 0 {
        return Ok(());
    }
    let mut entries: Vec<_> = fs::read_dir(dir)?
        .flatten()
        .filter_map(|e| {
            let p = e.path();
            let name = p.file_stem()?.to_str()?;
            if name.len() != 64 || !name.bytes().all(|b| b.is_ascii_hexdigit()) || !matches!(p.extension()?.to_str()?, "jpg" | "webp" | "txt") {
                return None;
            }
            let m = e.metadata().ok()?;
            Some((m.modified().ok()?, m.len(), p))
        })
        .collect();
    entries.sort_by_key(|(time, ..)| std::cmp::Reverse(*time));
    let mut bytes = 0;
    for (_, len, path) in entries {
        bytes += len;
        if bytes > 24 << 20 {
            let _ = fs::remove_file(path);
        }
    }
    Ok(())
}

fn load(dir: &Path, kind: Kind, file: &str, hash: &str, demo: bool) -> Option<Response> {
    decode(kind, verified(dir, kind, file, hash, demo)?)
}

#[cfg(feature = "phone")]
pub fn preview(dir: &Path, hash: &str) -> Option<Vec<u8>> {
    verified(dir, Kind::Photo, &Kind::Photo.filename(hash)?, hash, false)
}

fn verified(dir: &Path, kind: Kind, file: &str, hash: &str, demo: bool) -> Option<Vec<u8>> {
    #[cfg(any(feature = "desktop", feature = "phone"))]
    {
        static BUNDLED: &[(&str, &[u8])] = include!(concat!(env!("OUT_DIR"), "/store-assets.rs"));
        if let Some(&(_, bytes)) = BUNDLED.iter().find(|(name, _)| *name == file)
            && bytes.len() <= kind.limit() && korat_plugin_host::id_of(bytes) == hash {
            return Some(bytes.to_vec());
        }
    }
    if let Some(bytes) = cached(dir, file, hash, kind.limit()) {
        return Some(bytes);
    }
    if demo {
        return None;
    }
    let first = *PREFERRED.lock().unwrap_or_else(|p| p.into_inner());
    for offset in 0..SOURCES.len() {
        let index = (first + offset) % SOURCES.len();
        let url = format!("{}/{file}", SOURCES[index]);
        let Ok(bytes) = crate::net::get_bytes(&url, kind.limit() as u64, Duration::from_secs(4)) else { continue };
        if bytes.len() > kind.limit() || korat_plugin_host::id_of(&bytes) != hash {
            continue;
        }
        *PREFERRED.lock().unwrap_or_else(|p| p.into_inner()) = index;
        let _ = save(dir, file, &bytes);
        return Some(bytes);
    }
    None
}

impl Cache {
    fn request<T>(&self, app: &App, hash: &str, kind: Kind, show: impl FnOnce(&Item) -> Option<T>) -> Option<T> {
        let file = kind.filename(hash)?;
        let key = (kind, file.clone());
        let mut entries = self.entries.borrow_mut();
        let now = Instant::now();
        if let Some((at, item)) = entries.get_mut(&key) {
            if !matches!(item, Item::Failed) {
                *at = now;
                return show(item);
            }
            if at.elapsed() < Duration::from_secs(60) {
                return show(item);
            }
        }
        if entries.values().filter(|(_, v)| matches!(v, Item::Loading)).count() >= CONCURRENCY {
            return None;
        }
        if entries.len() >= MEMORY {
            let oldest = entries.iter().filter(|(_, (_, v))| !matches!(v, Item::Loading)).min_by_key(|(_, (at, _))| *at).map(|(s, _)| s.clone());
            if let Some(o) = oldest {
                entries.remove(&o);
            }
        }
        entries.insert(key.clone(), (now, Item::Loading));
        drop(entries);
        let demo = app.demo;
        let dir = if demo {
            std::env::var_os("KORAT_CATALOG_DIR").map(std::path::PathBuf::from).unwrap_or_else(|| "docs/catalog".into())
        } else {
            app.data_dir.join("cache/catalog")
        };
        let hash = hash.to_owned();
        let life = Arc::downgrade(&app.store.life);
        app.spawn(move |task| {
            let result = load(&dir, kind, &file, &hash, demo);
            task.post(move |app| {
                if life.upgrade().is_none() {
                    return;
                }
                let item = match result {
                    Some(Response::Pixels(px, w, h)) => Item::Photo(fluent::queue_image(px, w, h)),
                    Some(Response::Document(s)) => Item::Text(s.into()),
                    None => Item::Failed,
                };
                app.store.assets.entries.borrow_mut().insert(key, (Instant::now(), item));
                fluent::el::repaint();
            });
        });
        None
    }
    pub fn photo(&self, app: &App, hash: &str) -> Option<ImageId> {
        self.request(app, hash, Kind::Photo, |v| match v {
            Item::Photo(id) => Some(*id),
            _ => None,
        })
    }
    pub fn avatar(&self, app: &App, hash: &str) -> Option<ImageId> {
        self.request(app, hash, Kind::Avatar, |v| match v {
            Item::Photo(id) => Some(*id),
            _ => None,
        })
    }
    pub fn text(&self, app: &App, hash: &str) -> Option<Arc<str>> {
        self.request(app, hash, Kind::Text, |v| match v {
            Item::Text(s) => Some(s.clone()),
            Item::Failed => Some("".into()),
            _ => None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unreachable_image_returns_no_pixels() {
        let cache = Cache::default();
        let id = "a".repeat(64);
        let file = Kind::Photo.filename(&id).unwrap();
        cache.entries.borrow_mut().insert((Kind::Photo, file), (Instant::now(), Item::Failed));
        let app = App::new(std::env::temp_dir().join(format!("korat-preview-{}", std::process::id())), Arc::new(|| {}));
        assert!(cache.photo(&app, &id).is_none());
    }

    #[test]
    fn transparent_webp_reaches_the_renderer_with_alpha() {
        let img = image::RgbaImage::from_pixel(600, 210, image::Rgba([80, 160, 240, 72]));
        let mut bytes = std::io::Cursor::new(Vec::new());
        img.write_to(&mut bytes, image::ImageFormat::WebP).unwrap();
        assert!(decode(Kind::Avatar, bytes.get_ref().clone()).is_none());
        let Some(Response::Pixels(px, 600, 210)) = decode(Kind::Photo, bytes.into_inner()) else { panic!("WebP preview") };
        assert_eq!(&px[..4], &[80, 160, 240, 72]);
        let img = image::RgbaImage::new(128, 128);
        let mut bytes = std::io::Cursor::new(Vec::new());
        img.write_to(&mut bytes, image::ImageFormat::WebP).unwrap();
        assert!(decode(Kind::Photo, bytes.get_ref().clone()).is_none());
        assert!(matches!(decode(Kind::Avatar, bytes.into_inner()), Some(Response::Pixels(_, 128, 128))));
    }

    #[test]
    fn a_catalog_asset_is_bounded_and_checked_before_use() {
        let dir = std::env::temp_dir().join(format!("korat-asset-test-{}", std::process::id()));
        let data = b"Read me";
        let id = korat_plugin_host::id_of(data);
        let name = Kind::Text.filename(&id).unwrap();
        assert!(Kind::Photo.filename("../escape").is_none());
        save(&dir, &name, data).unwrap();
        assert!(cached(&dir, &name, &id, 3).is_none());
        assert!(cached(&dir, &name, &"f".repeat(64), 1024).is_none());
        assert_eq!(cached(&dir, &name, &id, 1024).unwrap(), data);
        assert!(decode(Kind::Photo, data.to_vec()).is_none());
        assert!(matches!(load(&dir, Kind::Text, &name, &id, true), Some(Response::Document(_))));
        let _ = std::fs::remove_file(dir.join(name));
        let _ = std::fs::remove_dir(dir);
    }
}
