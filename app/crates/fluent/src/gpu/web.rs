//! The renderer in a web page: the frame's instances and a list of draws go to the page's WebGL 2 (`app/web/gl.js`), which draws them
//! with the same shaders as wgpu does, translated by `build.rs`. Everything here is called on the one thread that has the canvas.

use bytemuck::{Pod, Zeroable};

use super::*;
use crate::theme::Theme;

/// A frame goes to the page's canvas, whichever that is.
pub struct Target;
pub type Sent = ();

#[link(wasm_import_module = "gl")]
unsafe extern "C" {
    /// Compiles the shaders (`SHADERS`).
    fn start(shaders: *const u8, len: usize);
    /// Pixels into the glyph atlas for words (`color` 0) or for pictures in words: a rectangle of one `side` large, whose first pixel is
    /// at `data`, `row` bytes from one row to the next.
    fn atlas(color: u32, side: u32, x: u32, y: u32, w: u32, h: u32, data: *const u8, row: u32);
    /// An image `w` by `h`; no data: nothing in it yet.
    fn image(id: u32, w: u32, h: u32, data: *const u8);
    fn image_write(id: u32, x: u32, y: u32, w: u32, h: u32, data: *const u8);
    fn image_free(id: u32);
    /// Draws a frame `w` by `h` (into the still if `still`): the globals, the instances, the draws (four numbers each).
    fn frame(globals: *const Globals, data: *const u8, len: usize, draws: *const [u32; 4], count: usize, w: u32, h: u32, still: u32);
    fn still_free();
}

/// The shaders as WebGL 2 takes them, by name: `{"rect": [vertex, fragment], …}`.
const SHADERS: &str = include_str!(concat!(env!("OUT_DIR"), "/shaders.json"));

/// What a draw draws: boxes, words, an image, the ground, the still.
const RECTS: u32 = 0;
const GLYPHS: u32 = 1;
const IMAGE: u32 = 2;
const GROUND: u32 = 3;
const STILL: u32 = 4;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Globals {
    viewport: [f32; 2],
    text_gamma: f32,
    noise_alpha: f32,
    mica_base: [f32; 4],
    mica_tint_a: [f32; 4],
    mica_tint_b: [f32; 4],
}

pub struct AtlasUpload<'a> {
    pub data: &'a [u8],
    pub bytes_per_pixel: u32,
    /// The atlas's side, in pixels, which is also a row of `data`. An atlas that grew since the last upload gets a texture of the new size,
    /// and the upload after a growth holds everything placed before it.
    pub stride: u32,
    pub rect: [u32; 4],
}

pub struct Renderer {
    /// This frame's instances and draws, kept so that a steady frame allocates nothing.
    data: Vec<u8>,
    draws: Vec<[u32; 4]>,
    /// The still that fades out over what is drawn: its size, how much of it is left.
    still: Option<((u32, u32), f32)>,
    /// How large the images of [`queue_image`] and the others are.
    sizes: std::collections::HashMap<u32, (u32, u32)>,
}

impl Renderer {
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        // SAFETY: the page reads the text while it is called
        unsafe { start(SHADERS.as_ptr(), SHADERS.len()) };
        Self { data: Vec::new(), draws: Vec::new(), still: None, sizes: Default::default() }
    }

    fn drain_image_queue(&mut self) {
        let mut queue = IMAGE_QUEUE.lock().unwrap_or_else(|p| p.into_inner());
        let Some(queue) = queue.as_mut() else { return };
        // SAFETY: (all of these) the page reads the pixels while it is called, as many as the size says, which was looked at
        for (id, rgba, w, h) in queue.uploads.drain(..) {
            if rgba.len() >= (w * h * 4) as usize {
                unsafe { image(id, w, h, rgba.as_ptr()) };
                self.sizes.insert(id, (w, h));
            }
        }
        for (id, w, h) in queue.blanks.drain(..).chain(queue.targets.drain(..)) {
            unsafe { image(id, w, h, std::ptr::null()) };
            self.sizes.insert(id, (w, h));
        }
        for write in queue.writes.drain(..) {
            let Some(size) = self.sizes.get(&write.id) else { continue };
            let ((x, y), (w, h)) = (write.origin, write.size);
            let pixels = (*write.pixels).as_ref();
            if x + w <= size.0 && y + h <= size.1 && pixels.len() >= (w * h * 4) as usize {
                unsafe { image_write(write.id, x, y, w, h, pixels.as_ptr()) };
            }
        }
        // (the glass is for native pages under the window, which a page has none of)
        queue.plates.clear();
        for id in queue.releases.drain(..) {
            if self.sizes.remove(&id).is_some() {
                unsafe { image_free(id) };
            }
        }
    }

    fn upload_atlas(&self, color: bool, up: &AtlasUpload<'_>) {
        let [x, y, w, h] = up.rect;
        if w == 0 || h == 0 {
            return;
        }
        let row = up.stride * up.bytes_per_pixel;
        let at = (y * row + x * up.bytes_per_pixel) as usize;
        assert!(up.data.len() >= at + ((h - 1) * row + w * up.bytes_per_pixel) as usize);
        // SAFETY: the rectangle is in the data, as just looked at
        unsafe { atlas(u32::from(color), up.stride, x, y, w, h, up.data[at..].as_ptr(), row) };
    }

    pub fn upload_mask_atlas(&self, up: &AtlasUpload<'_>) {
        self.upload_atlas(false, up);
    }

    pub fn upload_color_atlas(&self, up: &AtlasUpload<'_>) {
        self.upload_atlas(true, up);
    }

    /// Draws one frame, `size` of it.
    pub fn render(&mut self, scene: &Scene, theme: &Theme, _: &Target, size: (u32, u32)) -> Sent {
        self.drain_image_queue();
        self.draw(scene, theme, size, false);
    }

    /// Keeps a picture of the window as it was last drawn: `scene` and `theme` are what [`Self::render`] was last given.
    /// [`Self::fade_still`] says how much of it later frames show.
    pub fn keep_still(&mut self, scene: &Scene, theme: &Theme, size: (u32, u32)) {
        self.draw(scene, theme, size, true);
        self.still = Some((size, 0.0));
    }

    /// How much of the still the next frame shows over itself. Nothing lets go of it.
    pub fn fade_still(&mut self, opacity: f32) {
        if opacity <= 0.0 {
            if self.still.take().is_some() {
                // SAFETY: a plain call
                unsafe { still_free() };
            }
            return;
        }
        if let Some(still) = &mut self.still {
            still.1 = opacity;
        }
    }

    fn draw(&mut self, scene: &Scene, theme: &Theme, size: (u32, u32), into_still: bool) {
        let globals = Globals {
            viewport: [size.0 as f32, size.1 as f32],
            text_gamma: theme.text_gamma,
            noise_alpha: theme.noise_alpha,
            mica_base: theme.mica_base.to_linear_f32(),
            mica_tint_a: theme.mica_tint_a.to_linear_f32(),
            mica_tint_b: theme.mica_tint_b.to_linear_f32(),
        };
        let (data, draws) = (&mut self.data, &mut self.draws);
        data.clear();
        draws.clear();
        if !scene.ground_covered {
            draws.push([GROUND, 0, 0, 0]);
        }
        for layer in scene.layers.drawn() {
            if !layer.rects.is_empty() {
                draws.push([RECTS, data.len() as u32, layer.rects.len() as u32, 0]);
                data.extend_from_slice(bytemuck::cast_slice(&layer.rects));
            }
            for one in &layer.images {
                draws.push([IMAGE, data.len() as u32, 1, one.image.0]);
                data.extend_from_slice(bytemuck::bytes_of(&one.inst));
            }
            if !layer.glyphs.is_empty() {
                draws.push([GLYPHS, data.len() as u32, layer.glyphs.len() as u32, 0]);
                data.extend_from_slice(bytemuck::cast_slice(&layer.glyphs));
            }
        }
        if let Some(((w, h), opacity)) = self.still.filter(|s| s.1 > 0.0) {
            let whole = [0.0, 0.0, w as f32, h as f32];
            draws.push([STILL, data.len() as u32, 1, 0]);
            data.extend_from_slice(bytemuck::bytes_of(&ImageInst { rect: whole, clip: whole, uv: [0.0, 0.0, 1.0, 1.0], radii: [0.0; 4], opacity: [opacity, 0.0, 0.0, 0.0] }));
        }
        // SAFETY: the page reads all of it while it is called
        unsafe { frame(&globals, data.as_ptr(), data.len(), draws.as_ptr(), draws.len(), size.0, size.1, u32::from(into_still)) };
    }
}
