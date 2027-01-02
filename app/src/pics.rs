//! Pictures: decoded off the UI thread and kept as pixels. Each place a picture is drawn gets a texture of exactly the
//! size it takes there in device pixels, resampled on a worker thread (see `resample`), so the GPU draws it texel for
//! pixel: no shimmer from a large texture squeezed into a small well, no blur from a small one stretched over a big
//! one, and no more texels read per frame than are shown. A small texture made with the picture stands in until then.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, OnceLock, mpsc};
use std::time::{Duration, Instant};

use fluent::{ImageId, Rect, Ui};

use crate::resample;

/// How many times pixels were handed over for the GPU: they go there with the next frame drawn, so one has to be.
static HANDED: AtomicU64 = AtomicU64::new(0);

pub fn handed() -> u64 {
    HANDED.load(Relaxed)
}

/// Writes a part of a live picture (RGBA), as `fluent::write_image`.
pub fn write(id: ImageId, (x, y, w, h): (u32, u32, u32, u32), rgba: Vec<u8>) {
    fluent::write_image(id, x, y, w, h, rgba);
    HANDED.fetch_add(1, Relaxed);
}

/// A picture: `id` names it (and is the texture that stands in for it); `w` x `h` is the size of the pixels kept.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pic {
    pub id: ImageId,
    pub w: u32,
    pub h: u32,
}

impl Pic {
    pub fn release(self) {
        match lock().remove(&self.id.0) {
            Some(e) => {
                fluent::release_image(e.stand_in.id);
                for p in e.places {
                    p.shown.into_iter().chain(p.ready).for_each(|t| fluent::release_image(t.id));
                }
            }
            None => fluent::release_image(self.id),
        }
    }
}

/// Where a picture is drawn: each keeps a texture of the size it is drawn at there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Spot {
    /// A node's well, a thumbnail.
    Node = 0,
    /// The viewer, an editor.
    Big = 1,
}

/// The pixels kept of a picture: its longer side at most this.
pub const FULL: u32 = 4096;
/// The texture made with a picture, until the size it is drawn at is known: whole boxes of the picture, its longer side
/// near this.
const STAND_IN: u32 = 512;
/// A drawn texture's longer side and area at most (past them the GPU stretches it).
const MOST_SIDE: f32 = 4096.0;
const MOST_AREA: f32 = 16.0 * 1024.0 * 1024.0;
/// A size that holds this long gets its own texture; one far from the texture's (see `pick`), at once.
const SETTLE: Duration = Duration::from_millis(120);
/// A place's texture not drawn for this long goes (the stand-in stays).
const IDLE: Duration = Duration::from_secs(30);

struct Tex {
    id: ImageId,
    w: u32,
    h: u32,
}

#[derive(Default)]
struct Place {
    shown: Option<Tex>,
    /// Made by the worker, shown from the next draw.
    ready: Option<Tex>,
    /// The size a texture is being made at.
    asked: Option<(u32, u32)>,
    /// Waiting in the worker's queue.
    queued: bool,
    /// The size last drawn at, since when.
    seen: (u32, u32),
    seen_at: Option<Instant>,
    drawn: Option<Instant>,
    /// The frame it was last drawn in, the largest size it was drawn at in that frame and in the one before. (Drawn
    /// twice at once at two sizes, it is made at the larger, which the other then shrinks, rather than at each in turn.)
    frame: u64,
    this: (u32, u32),
    before: (u32, u32),
}

struct Entry {
    /// RGBA, premultiplied unless `opaque`.
    px: Arc<Vec<u8>>,
    w: u32,
    h: u32,
    opaque: bool,
    stand_in: Tex,
    places: [Place; 2],
}

static PICS: LazyLock<Mutex<HashMap<u32, Entry>>> = LazyLock::new(Mutex::default);
/// Counts frames (see `sweep`).
static FRAME: AtomicU64 = AtomicU64::new(0);
static WORK: OnceLock<Mutex<mpsc::Sender<(u32, usize)>>> = OnceLock::new();
static WAKE: OnceLock<Box<dyn Fn() + Send + Sync>> = OnceLock::new();

fn lock() -> MutexGuard<'static, HashMap<u32, Entry>> {
    PICS.lock().unwrap_or_else(|p| p.into_inner())
}

/// What makes the window take a frame (a texture made in the background is drawn then).
pub fn set_wake(f: impl Fn() + Send + Sync + 'static) {
    let _ = WAKE.set(Box::new(f));
}

/// The pixels as a texture of `size`.
fn make(px: &[u8], w: u32, h: u32, opaque: bool, (tw, th): (u32, u32)) -> Tex {
    upload(resample::resize(px, w, h, tw, th), opaque, (tw, th))
}

/// Premultiplied pixels as a texture.
fn upload(mut out: Vec<u8>, opaque: bool, (tw, th): (u32, u32)) -> Tex {
    if !opaque {
        resample::unpremultiply(&mut out);
    }
    let id = fluent::queue_image(out, tw, th);
    HANDED.fetch_add(1, Relaxed);
    Tex { id, w: tw, h: th }
}

/// `(w, h)` with its longer side at most `side`.
fn within((w, h): (u32, u32), side: u32) -> (u32, u32) {
    if w.max(h) <= side {
        return (w, h);
    }
    let k = side as f32 / w.max(h) as f32;
    (((w as f32 * k).round() as u32).max(1), ((h as f32 * k).round() as u32).max(1))
}

fn ask(key: u32, place: usize) {
    let tx = WORK.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<(u32, usize)>();
        let _ = std::thread::Builder::new().name("korat-pics".into()).spawn(move || {
            for (key, place) in rx {
                let job = {
                    let mut pics = lock();
                    let Some(e) = pics.get_mut(&key) else { continue };
                    let p = &mut e.places[place];
                    p.queued = false;
                    let Some(size) = p.asked else { continue };
                    (e.px.clone(), e.w, e.h, e.opaque, size)
                };
                let (px, w, h, opaque, size) = job;
                let tex = make(&px, w, h, opaque, size);
                match lock().get_mut(&key) {
                    Some(e) => {
                        let p = &mut e.places[place];
                        if p.asked == Some(size) {
                            p.asked = None;
                        }
                        if let Some(old) = p.ready.replace(tex) {
                            fluent::release_image(old.id);
                        }
                    }
                    None => fluent::release_image(tex.id),
                }
                if let Some(wake) = WAKE.get() {
                    wake();
                }
            }
        });
        Mutex::new(tx)
    });
    let _ = tx.lock().unwrap_or_else(|p| p.into_inner()).send((key, place));
}

/// The texture to draw `pic` with at `want` device pixels, and whether to look again in a moment (the size is new: it
/// gets its texture once it holds).
fn pick(pic: Pic, want: (u32, u32), place: usize) -> (ImageId, bool) {
    pick_in(pic, want, place, FRAME.load(Relaxed))
}

fn pick_in(pic: Pic, want: (u32, u32), place: usize, frame: u64) -> (ImageId, bool) {
    let mut pics = lock();
    let Some(e) = pics.get_mut(&pic.id.0) else { return (pic.id, false) };
    let now = Instant::now();
    let p = &mut e.places[place];
    p.drawn = Some(now);
    if p.frame != frame {
        p.before = if p.frame + 1 == frame { p.this } else { (0, 0) };
        (p.frame, p.this) = (frame, (0, 0));
    }
    let larger = |a: (u32, u32), b: (u32, u32)| if u64::from(b.0) * u64::from(b.1) > u64::from(a.0) * u64::from(a.1) { b } else { a };
    p.this = larger(p.this, want);
    let want = larger(want, p.before);
    if let Some(t) = p.ready.take()
        && let Some(old) = p.shown.replace(t)
    {
        fluent::release_image(old.id);
    }
    let tex = p.shown.as_ref().unwrap_or(&e.stand_in);
    let (id, have) = (tex.id, (tex.w, tex.h));
    if have == want || p.asked == Some(want) {
        return (id, false);
    }
    // (half again as many texels as pixels shimmers and a quarter too few blurs: made at once; nearer, while the size
    // keeps changing (a zoom), the texture there is good enough until it holds)
    let ratio = have.0 as f32 / want.0.max(1) as f32;
    let held = p.seen == want && p.seen_at.is_some_and(|at| now.duration_since(at) >= SETTLE);
    if held || !(0.75..=1.5).contains(&ratio) {
        p.asked = Some(want);
        if !std::mem::replace(&mut p.queued, true) {
            drop(pics);
            ask(pic.id.0, place);
        }
        return (id, false);
    }
    if p.seen != want {
        (p.seen, p.seen_at) = (want, Some(now));
    }
    (id, true)
}

/// The device pixels of `r`, within what a texture may be.
fn device_size(r: Rect, scale: f32) -> Option<(u32, u32)> {
    let (w, h) = ((r.w * scale).round(), (r.h * scale).round());
    if w < 1.0 || h < 1.0 {
        return None;
    }
    let k = (MOST_SIDE / w.max(h)).min((MOST_AREA / (w * h)).sqrt()).min(1.0);
    Some((((w * k).round() as u32).max(1), ((h * k).round() as u32).max(1)))
}

/// Draws `pic` over `r` (as `Ui::image`), with a texture of the size it takes there once there is one.
pub fn draw(ui: &mut Ui<'_>, pic: Pic, r: Rect, radius: f32, opacity: f32, spot: Spot) {
    let Some(want) = device_size(r, ui.scale) else { return };
    let (id, again) = pick(pic, want, spot as usize);
    if again {
        ui.repaint_after(SETTLE.as_secs_f32() + 0.02);
    }
    ui.image(id, r, radius, opacity);
    // (the line around everything with round corners)
    if radius > 0.0 && opacity >= 1.0 {
        ui.block(r, radius, fluent::Color::TRANSPARENT);
    }
}

/// The size `pic` was last drawn at in `spot`, when it has a texture of its own there.
pub fn shown_size(pic: Pic, spot: Spot) -> Option<(u32, u32)> {
    let pics = lock();
    let p = &pics.get(&pic.id.0)?.places[spot as usize];
    p.ready.as_ref().or(p.shown.as_ref()).map(|t| (t.w, t.h))
}

/// The pixels kept of `pic` (RGBA), when they are the picture's own: solid (kept as they are) and not made smaller than
/// `natural`. Shared, not copied.
pub fn pixels(pic: Pic, natural: (u32, u32)) -> Option<Arc<Vec<u8>>> {
    let pics = lock();
    let e = pics.get(&pic.id.0)?;
    (e.opaque && (e.w, e.h) == natural).then(|| e.px.clone())
}

/// The pixels of `pic` (RGBA, colours times alpha), its longer side at most `side`, and their size.
#[cfg(feature = "phone")]
pub fn smaller(pic: Pic, side: u32) -> Option<(Vec<u8>, u32, u32)> {
    let (px, w, h) = {
        let pics = lock();
        let e = pics.get(&pic.id.0)?;
        (e.px.clone(), e.w, e.h)
    };
    let (tw, th) = within((w, h), side);
    Some((if (tw, th) == (w, h) { px.to_vec() } else { resample::resize(&px, w, h, tw, th) }, tw, th))
}

/// Whether nothing of `pic` is see-through.
pub fn opaque(pic: Pic) -> bool {
    lock().get(&pic.id.0).is_none_or(|e| e.opaque)
}

/// How solid each of the pixels kept is, and their size; `None` when all of them are.
pub fn alpha(pic: Pic) -> Option<(u32, u32, Vec<u8>)> {
    let (px, w, h) = {
        let pics = lock();
        let e = pics.get(&pic.id.0).filter(|e| !e.opaque)?;
        (e.px.clone(), e.w, e.h)
    };
    Some((w, h, px.chunks_exact(4).map(|p| p[3]).collect()))
}

/// Colours from all over a picture, `n` by `n` of them (as they are over black).
pub fn samples(pic: Pic, n: u32) -> Vec<[u8; 3]> {
    let pics = lock();
    let Some(e) = pics.get(&pic.id.0) else { return Vec::new() };
    let at = |k: u32, of: u32| ((k * 2 + 1) * of / (n * 2)).min(of - 1);
    (0..n * n).map(|i| ((at(i / n, e.h) * e.w + at(i % n, e.w)) * 4) as usize).filter_map(|i| e.px.get(i..i + 3)?.try_into().ok()).collect()
}

/// Waits (at most `most`) until the worker has made every texture asked for; answers whether one waits to be drawn
/// (a frame is owed). For runs that end in a picture of the window: tests, screenshots.
pub fn settle(most: Duration) -> bool {
    let until = Instant::now() + most;
    loop {
        let (busy, ready) = lock().values().flat_map(|e| &e.places).fold((false, false), |(b, r), p| (b || p.asked.is_some() || p.queued, r || p.ready.is_some()));
        if !busy || Instant::now() >= until {
            return ready;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// Ends a frame; lets go of the textures of places not drawn for a while (every few seconds at most).
pub fn sweep() {
    FRAME.fetch_add(1, Relaxed);
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    {
        let mut last = LAST.lock().unwrap_or_else(|p| p.into_inner());
        if last.is_some_and(|t| t.elapsed() < Duration::from_secs(5)) {
            return;
        }
        *last = Some(Instant::now());
    }
    for e in lock().values_mut() {
        for p in &mut e.places {
            if p.drawn.is_some_and(|t| t.elapsed() > IDLE) && p.asked.is_none() {
                p.shown.take().into_iter().chain(p.ready.take()).for_each(|t| fluent::release_image(t.id));
                (p.drawn, p.seen_at) = (None, None);
            }
        }
    }
}

/// Decodes any common format and keeps it (its longer side at most `max_side`). Also answers the natural size.
pub fn texture(bytes: &[u8], max_side: u32) -> Result<(Pic, (u32, u32)), String> {
    texture_sized(bytes, max_side, None)
}

/// The same, its stand-in made at `size` (where the picture it follows was drawn) rather than small.
pub fn texture_sized(bytes: &[u8], max_side: u32, size: Option<(u32, u32)>) -> Result<(Pic, (u32, u32)), String> {
    let img = crate::decode::decode(bytes)?;
    let natural = img.dimensions();
    Ok((of_rgba(img, max_side, size), natural))
}

/// Keeps `img` as a picture (its longer side at most `max_side`).
pub fn of_rgba(img: image::RgbaImage, max_side: u32, size: Option<(u32, u32)>) -> Pic {
    let natural = img.dimensions();
    let mut px = img.into_raw();
    let opaque = resample::opaque(&px);
    if !opaque {
        resample::premultiply(&mut px);
    }
    let (w, h) = within(natural, max_side);
    if (w, h) != natural {
        px = resample::resize(&px, natural.0, natural.1, w, h);
    }
    // (one of a given size is the size it is shown at, so filtered; else only a moment's stand-in: boxes cost a tenth)
    let stand_in = match size {
        Some(size) => make(&px, w, h, opaque, size),
        None => {
            let k = (w.max(h) as f32 / STAND_IN as f32).round().max(1.0) as u32;
            let (boxed, bw, bh) = resample::shrink(&px, w, h, k);
            upload(boxed, opaque, (bw, bh))
        }
    };
    let id = stand_in.id;
    lock().insert(id.0, Entry { px: Arc::new(px), w, h, opaque, stand_in, places: Default::default() });
    Pic { id, w, h }
}

/// The bytes of a `data:...;base64,` URL.
pub fn data_url_bytes(url: &str) -> Option<Vec<u8>> {
    let at = url.find(";base64,")?;
    base64_simd::STANDARD.decode_to_vec(url[at + 8..].trim()).ok()
}

/// Full RGBA of encoded bytes, for the clipboard.
pub fn rgba(bytes: &[u8]) -> Option<(Vec<u8>, u32, u32)> {
    let img = crate::decode::decode(bytes).ok()?;
    let (w, h) = img.dimensions();
    Some((img.into_raw(), w, h))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes() {
        assert_eq!(within((4000, 2000), 1000), (1000, 500));
        assert_eq!(within((640, 480), 1000), (640, 480));
        assert_eq!(device_size(fluent::rect(10.3, 0.0, 100.2, 50.0), 2.0), Some((200, 100)));
        assert_eq!(device_size(fluent::rect(0.0, 0.0, 10000.0, 5000.0), 2.0), Some((4096, 2048)));
        assert_eq!(device_size(fluent::rect(0.0, 0.0, 0.2, 50.0), 2.0), None);
    }

    #[test]
    fn kept_and_released() {
        let img = image::RgbaImage::from_pixel(1000, 600, image::Rgba([10, 20, 30, 255]));
        let pic = of_rgba(img, 800, None);
        assert_eq!((pic.w, pic.h), (800, 480));
        {
            let pics = lock();
            let e = &pics[&pic.id.0];
            assert!(e.opaque);
            // (whole 2 x 2 boxes of what is kept)
            assert_eq!((e.stand_in.w, e.stand_in.h), (400, 240));
        }
        pic.release();
        assert!(!lock().contains_key(&pic.id.0));
    }

    #[test]
    fn two_sizes_at_once_settle_on_the_larger() {
        let pic = of_rgba(image::RgbaImage::from_pixel(1000, 1000, image::Rgba([1, 2, 3, 255])), FULL, None);
        for frame in 0..4 {
            pick_in(pic, (100, 100), 1, frame);
            pick_in(pic, (700, 700), 1, frame);
        }
        settle(Duration::from_secs(5));
        for frame in 4..8 {
            pick_in(pic, (100, 100), 1, frame);
            pick_in(pic, (700, 700), 1, frame);
            settle(Duration::from_secs(5));
        }
        let got = {
            let pics = lock();
            let p = &pics[&pic.id.0].places[1];
            (p.asked, p.queued, p.shown.as_ref().map(|t| (t.w, t.h)))
        };
        assert_eq!(got, (None, false, Some((700, 700))));
        pic.release();
    }

    #[test]
    fn near_sizes_wait_far_ones_do_not() {
        let pic = of_rgba(image::RgbaImage::from_pixel(1000, 1000, image::Rgba([1, 2, 3, 255])), FULL, None);
        // the stand-in is 512: 600 is near (waits for the size to hold), 300 far (asked at once)
        assert!(pick(pic, (600, 600), 0).1);
        assert!(!pick(pic, (300, 300), 1).1);
        let asked = lock()[&pic.id.0].places[1].asked.is_some();
        assert!(asked || shown_size(pic, Spot::Big).is_some());
        pic.release();
    }
}
