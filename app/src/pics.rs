//! Pictures: decoded off the UI thread, sized down to what they are shown at, and handed to the GPU as textures.

use fluent::ImageId;
use image::GenericImageView;

/// A texture and the size it was made at.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pic {
    pub id: ImageId,
    pub w: u32,
    pub h: u32,
}

impl Pic {
    pub fn release(self) {
        fluent::release_image(self.id);
    }
}

/// Feed and viewer pictures: big enough to look at full screen.
pub const FULL: u32 = 2048;
/// Inputs on a canvas.
pub const CANVAS: u32 = 1600;

/// Decodes any common format, shrinks it so its longer side is at most `max_side`, and queues it as a texture.
/// Also answers the natural size.
pub fn texture(bytes: &[u8], max_side: u32) -> Result<(Pic, (u32, u32)), String> {
    let img = image::load_from_memory(bytes).map_err(|e| format!("不是能读的图片：{e}"))?;
    Ok(texture_of(&img, max_side))
}

pub fn texture_of(img: &image::DynamicImage, max_side: u32) -> (Pic, (u32, u32)) {
    let natural = img.dimensions();
    let small;
    let img = if natural.0.max(natural.1) > max_side {
        small = img.resize(max_side, max_side, image::imageops::FilterType::Triangle);
        &small
    } else {
        img
    };
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    (Pic { id: fluent::queue_image(rgba.into_raw(), w, h), w, h }, natural)
}

/// The bytes of a `data:...;base64,` URL.
pub fn data_url_bytes(url: &str) -> Option<Vec<u8>> {
    let at = url.find(";base64,")?;
    base64_simd::STANDARD.decode_to_vec(url[at + 8..].trim()).ok()
}

/// Full RGBA of encoded bytes, for the clipboard.
pub fn rgba(bytes: &[u8]) -> Option<(Vec<u8>, u32, u32)> {
    let img = image::load_from_memory(bytes).ok()?.to_rgba8();
    let (w, h) = img.dimensions();
    Some((img.into_raw(), w, h))
}
