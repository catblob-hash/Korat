//! What a frame is made of: instance arrays, and the pictures they show. A renderer turns them into a few draw calls: on wgpu
//! (`gpu/native.rs`), or on the WebGL of the page the app runs in (`gpu/web.rs`).

use bytemuck::{Pod, Zeroable};

use crate::theme::Color;

#[cfg(not(target_family = "wasm"))]
#[path = "gpu/native.rs"]
mod draw;
#[cfg(target_family = "wasm")]
#[path = "gpu/web.rs"]
mod draw;

pub use draw::*;

/// At 2x, each distinct glyph takes up to four subpixel variants, and CJK text has thousands of distinct glyphs: what the atlases may grow
/// to. Each starts a quarter of that a side and doubles as it fills, so what it takes here and on the GPU follows what has been shown. At
/// full size the two took 32 MiB on the GPU from the first frame, and their copies here up to as much again, for a few hundred glyphs.
pub const MASK_ATLAS_SIZE: u32 = 4096;
pub const COLOR_ATLAS_SIZE: u32 = 2048;
pub const MASK_ATLAS_START: u32 = MASK_ATLAS_SIZE / 4;
pub const COLOR_ATLAS_START: u32 = COLOR_ATLAS_SIZE / 4;

pub const KIND_RECT: f32 = 0.0;
pub const KIND_ARC: f32 = 2.0;
pub const KIND_LINE: f32 = 3.0;
pub const KIND_ACRYLIC: f32 = 4.0;
/// A line that fades out towards both ends in steps, down where its first parameter is 1. `radii` holds how long a step is, how many there are
/// and how much further out its ends really are than the box; `fill2`, `border` and `border2`, a byte each, how strong it is on them.
pub const KIND_FADED: f32 = 5.0;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Debug)]
pub struct RectInst {
    pub rect: [f32; 4],
    pub clip: [f32; 4],
    pub radii: [f32; 4],
    pub fill: Color,
    pub fill2: Color,
    pub border: Color,
    pub border2: Color,
    pub params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Debug, Default)]
pub struct GlyphInst {
    pub pos: [f32; 2],
    pub size: [u16; 2],
    pub uv: [u16; 2],
    pub color: Color,
    pub clip: [i16; 4],
    pub flags: u32,
}

pub const GLYPH_COLOR: u32 = 1;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Debug)]
pub struct ImageInst {
    pub rect: [f32; 4],
    pub clip: [f32; 4],
    pub uv: [f32; 4],
    /// Top-left, top-right, bottom-right, bottom-left.
    pub radii: [f32; 4],
    pub opacity: [f32; 4],
}

#[derive(Clone, Copy, Debug)]
pub struct ImageDraw {
    pub image: ImageId,
    pub inst: ImageInst,
    /// Every pixel of the image is known to be solid, so it hides whatever lies under it, within its corners.
    pub opaque: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ImageId(pub u32);

/// Images a view asks for while it has no renderer in reach. Views run with `&mut App` and a `Ui`, the renderer belongs
/// to whoever owns the window, so ids are handed out here at once and the pixels reach the GPU at the next `render`.
/// Ids from here sit in a range of their own, so they never meet the slots `add_image` reuses.
const QUEUED_IMAGE_BASE: u32 = 1 << 24;

#[derive(Default)]
struct ImageQueue {
    next: u32,
    uploads: Vec<(u32, Vec<u8>, u32, u32)>,
    /// Textures a live image gets, with nothing in them yet.
    blanks: Vec<(u32, u32, u32)>,
    /// Textures a live pass can draw into, as well as have pixels written to.
    targets: Vec<(u32, u32, u32)>,
    writes: Vec<ImageWrite>,
    #[cfg(target_os = "macos")]
    surfaces: Vec<(u32, SurfaceFrame)>,
    plates: Vec<PlatePass>,
    releases: Vec<u32>,
}

/// One go at working out the glass on the GPU: see [`blur_into`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlatePass {
    pub source: ImageId,
    pub target: ImageId,
    /// In the target's pixels.
    pub sigma: f32,
    pub saturate: f32,
}

/// A decoded picture in memory the GPU can read as it is: no copy on the way, whatever its size.
#[cfg(target_os = "macos")]
pub struct SurfaceFrame {
    /// An `IOSurfaceRef`, BGRA, kept alive by `keep`.
    pub surface: *mut std::ffi::c_void,
    pub width: u32,
    pub height: u32,
    /// What holds the memory. It goes once the GPU is done with the last frame that sampled it, and only then can the decoder reuse it.
    pub keep: Box<dyn Send>,
}

// SAFETY: an IOSurface may be used from any thread, and `keep` is `Send`.
#[cfg(target_os = "macos")]
unsafe impl Send for SurfaceFrame {}

/// Pixels going into part of an image that is already on the GPU.
struct ImageWrite {
    id: u32,
    origin: (u32, u32),
    size: (u32, u32),
    pixels: Box<dyn AsRef<[u8]> + Send>,
}

static IMAGE_QUEUE: std::sync::Mutex<Option<ImageQueue>> = std::sync::Mutex::new(None);

/// Uploads straight-alpha RGBA at the next frame and returns its id now. Callable from any thread.
pub fn queue_image(rgba: Vec<u8>, width: u32, height: u32) -> ImageId {
    let mut queue = IMAGE_QUEUE.lock().unwrap_or_else(|p| p.into_inner());
    let queue = queue.get_or_insert_with(ImageQueue::default);
    let id = QUEUED_IMAGE_BASE + queue.next;
    queue.next += 1;
    queue.uploads.push((id, rgba, width, height));
    ImageId(id)
}

/// An image whose pixels keep changing: a texture of this size, filled by [`write_image`]. Callable from any thread.
pub fn queue_live_image(width: u32, height: u32) -> ImageId {
    let mut queue = IMAGE_QUEUE.lock().unwrap_or_else(|p| p.into_inner());
    let queue = queue.get_or_insert_with(ImageQueue::default);
    let id = QUEUED_IMAGE_BASE + queue.next;
    queue.next += 1;
    queue.blanks.push((id, width, height));
    ImageId(id)
}

/// The same with a texture that a live pass can draw into too: [`blur_into`]. Callable from any thread.
pub fn queue_target_image(width: u32, height: u32) -> ImageId {
    let mut queue = IMAGE_QUEUE.lock().unwrap_or_else(|p| p.into_inner());
    let queue = queue.get_or_insert_with(ImageQueue::default);
    let id = QUEUED_IMAGE_BASE + queue.next;
    queue.next += 1;
    queue.targets.push((id, width, height));
    ImageId(id)
}

/// An image with no texture of its own, showing whichever surface [`show_surface`] was last given. Nothing draws until the first.
#[cfg(target_os = "macos")]
pub fn queue_surface_image() -> ImageId {
    let mut queue = IMAGE_QUEUE.lock().unwrap_or_else(|p| p.into_inner());
    let queue = queue.get_or_insert_with(ImageQueue::default);
    let id = QUEUED_IMAGE_BASE + queue.next;
    queue.next += 1;
    ImageId(id)
}

/// Shows a surface in an image from the next frame on.
#[cfg(target_os = "macos")]
pub fn show_surface(id: ImageId, frame: SurfaceFrame) {
    let mut queue = IMAGE_QUEUE.lock().unwrap_or_else(|p| p.into_inner());
    let queue = queue.get_or_insert_with(ImageQueue::default);
    // One not drawn yet never will be. Letting go of it gives the decoder its memory back.
    queue.surfaces.retain(|(queued, _)| *queued != id.0);
    queue.surfaces.push((id.0, frame));
}

/// Fills `target`, a [`queue_target_image`], with `source` shrunk, blurred and saturated, on the GPU, before the next frame draws. For a
/// target asked for more than once before that frame, the last request stands.
pub fn blur_into(pass: PlatePass) {
    let mut queue = IMAGE_QUEUE.lock().unwrap_or_else(|p| p.into_inner());
    let queue = queue.get_or_insert_with(ImageQueue::default);
    queue.plates.retain(|queued| queued.target != pass.target);
    queue.plates.push(pass);
}

/// Replaces a rectangle of an image with tightly packed RGBA at the next frame, without touching the rest. It costs what
/// the rectangle costs, so a small change to a large picture stays small.
pub fn write_image(id: ImageId, x: u32, y: u32, width: u32, height: u32, rgba: impl AsRef<[u8]> + Send + 'static) {
    let mut queue = IMAGE_QUEUE.lock().unwrap_or_else(|p| p.into_inner());
    queue.get_or_insert_with(ImageQueue::default).writes.push(ImageWrite { id: id.0, origin: (x, y), size: (width, height), pixels: Box::new(rgba) });
}

/// Frees an image from [`queue_image`] at the next frame.
pub fn release_image(id: ImageId) {
    let mut queue = IMAGE_QUEUE.lock().unwrap_or_else(|p| p.into_inner());
    queue.get_or_insert_with(ImageQueue::default).releases.push(id.0);
}

/// Lets go of what waits for a renderer, where there is none.
pub fn forget_queued() {
    if let Some(queue) = IMAGE_QUEUE.lock().unwrap_or_else(|p| p.into_inner()).as_mut() {
        *queue = ImageQueue { next: queue.next, ..ImageQueue::default() };
    }
}

#[derive(Default)]
pub struct Layer {
    pub rects: Vec<RectInst>,
    pub images: Vec<ImageDraw>,
    pub glyphs: Vec<GlyphInst>,
}

impl Layer {
    fn clear(&mut self) {
        self.rects.clear();
        self.images.clear();
        self.glyphs.clear();
    }
}

/// The page, then what floats over it, each in a band of its own that draws wholly over the one before. An element tree spends a layer per
/// overlay and per scroller, and a layer draws its boxes before its text, so two surfaces that shared one would let the lower one's text
/// through the upper one's box. So a band never runs out: it holds as many layers as are asked of it, and only those cost anything.
pub const LAYER_BASE: usize = 0;
pub(crate) const BAND_SHIFT: u32 = 16;
const BAND_SLOTS: usize = (1 << BAND_SHIFT) - 1;
pub const LAYER_MODAL: usize = 1 << BAND_SHIFT;
pub const LAYER_POPUP: usize = 2 << BAND_SHIFT;
/// Where hover text is drawn: a cut line's whole words, and why something is disabled.
pub const LAYER_TOOLTIP: usize = 3 << BAND_SHIFT;
const BANDS: usize = 4;

static NO_LAYER: Layer = Layer { rects: Vec::new(), images: Vec::new(), glyphs: Vec::new() };

/// A frame's layers, addressed as `LAYER_POPUP + n`. Reading one nothing has drawn in finds it empty; writing to one makes it.
#[derive(Default)]
pub struct Layers {
    bands: [Vec<Layer>; BANDS],
}

impl Layers {
    /// In the order they draw.
    pub fn iter(&self) -> std::vec::IntoIter<&Layer> {
        self.drawn().collect::<Vec<_>>().into_iter()
    }

    pub(crate) fn drawn(&self) -> impl Iterator<Item = &Layer> {
        self.bands.iter().flatten()
    }

    pub(crate) fn drawn_mut(&mut self) -> impl Iterator<Item = &mut Layer> {
        self.bands.iter_mut().flatten()
    }

    /// Those above the page, in the order they draw.
    pub fn over_the_page(&self) -> impl Iterator<Item = &Layer> {
        self.bands[1..].iter().flatten()
    }
}

impl std::ops::Index<usize> for Layers {
    type Output = Layer;

    fn index(&self, layer: usize) -> &Layer {
        self.bands[layer >> BAND_SHIFT].get(layer & BAND_SLOTS).unwrap_or(&NO_LAYER)
    }
}

impl std::ops::IndexMut<usize> for Layers {
    fn index_mut(&mut self, layer: usize) -> &mut Layer {
        let (band, slot) = (&mut self.bands[layer >> BAND_SHIFT], layer & BAND_SLOTS);
        if slot >= band.len() {
            band.resize_with(slot + 1, Layer::default);
        }
        &mut band[slot]
    }
}

/// What a layer held when a mark was taken: boxes, glyphs, images.
type Held = (usize, usize, usize);

/// One frame's worth of geometry. Its buffers are kept between frames, so that a steady scene allocates
/// nothing at all.
#[derive(Default)]
pub struct Scene {
    pub layers: Layers,
    /// The counts of every open `Ui::paint_mark`. Here rather than on the stack because the element tree paints by recursion, and it outlives the `Ui` so that it allocates once.
    marks: Vec<Held>,
    /// Something solid covers the whole window, so the ground under everything has nothing to show.
    pub ground_covered: bool,
    /// [`Self::cull_occluded`]'s working space, kept so that a steady frame allocates nothing.
    pub(crate) surfaces: Vec<crate::occlusion::Surface>,
    pub(crate) extra_rects: Vec<(usize, RectInst)>,
}

impl Scene {
    pub fn clear(&mut self) {
        for l in self.layers.drawn_mut() {
            l.clear();
        }
        self.marks.clear();
        self.ground_covered = false;
    }

    /// Notes how much every layer holds, band by band, each band's count first since a band may have grown by the time the mark is closed.
    pub(crate) fn mark(&mut self) -> usize {
        let mark = self.marks.len();
        for band in &self.layers.bands {
            self.marks.push((band.len(), 0, 0));
            self.marks.extend(band.iter().map(|layer| (layer.rects.len(), layer.glyphs.len(), layer.images.len())));
        }
        mark
    }

    /// Closes a mark, handing over every layer (and which it is) with what it held then: nothing, for one made since.
    pub(crate) fn close_mark(&mut self, mark: usize, mut each: impl FnMut(usize, &mut Layer, Held)) {
        let mut at = mark;
        for (band_no, band) in self.layers.bands.iter_mut().enumerate() {
            let known = self.marks[at].0;
            at += 1;
            for (slot, layer) in band.iter_mut().enumerate() {
                each((band_no << BAND_SHIFT) + slot, layer, if slot < known { self.marks[at + slot] } else { (0, 0, 0) });
            }
            at += known;
        }
        self.marks.truncate(mark);
    }

    /// What one band draws within `area` (left, top, right, bottom, in pixels of the target), layer by layer, without those that draw nothing
    /// there.
    pub(crate) fn cut(&self, band: usize, area: [f32; 4]) -> Vec<Layer> {
        let within = |c: [f32; 4]| [c[0].max(area[0]), c[1].max(area[1]), c[2].min(area[2]), c[3].min(area[3])];
        let shows = |[x, y, w, h]: [f32; 4], c: &[f32; 4]| x.max(c[0]) < (x + w).min(c[2]) && y.max(c[1]) < (y + h).min(c[3]);
        let cut = |layer: &Layer| Layer {
            rects: layer.rects.iter().map(|r| RectInst { clip: within(r.clip), ..*r }).filter(|r| shows(r.rect, &r.clip)).collect(),
            glyphs: layer.glyphs.iter().map(|g| GlyphInst { clip: within(g.clip.map(f32::from)).map(|at| at as i16), ..*g }).filter(|g| shows([g.pos[0], g.pos[1], f32::from(g.size[0]), f32::from(g.size[1])], &g.clip.map(f32::from))).collect(),
            images: layer.images.iter().map(|i| ImageDraw { inst: ImageInst { clip: within(i.inst.clip), ..i.inst }, opaque: false, ..*i }).filter(|i| shows(i.inst.rect, &i.inst.clip)).collect(),
        };
        self.layers.bands[band].iter().map(cut).filter(|l| !(l.rects.is_empty() && l.glyphs.is_empty() && l.images.is_empty())).collect()
    }

    /// Whether anything of an image is drawn this frame.
    pub fn draws_image(&self, image: ImageId) -> bool {
        self.layers.drawn().any(|layer| layer.images.iter().any(|draw| draw.image == image))
    }

    pub fn counts(&self) -> (usize, usize) {
        let rects = self.layers.drawn().map(|l| l.rects.len()).sum();
        let glyphs = self.layers.drawn().map(|l| l.glyphs.len()).sum();
        (rects, glyphs)
    }
}
