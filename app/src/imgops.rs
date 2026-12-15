//! Pixel work done on this machine: painting masks and colour maps, making a colour-region map or a depth map ready from
//! a picture, encoding what a request carries.

use std::io::Cursor;

use image::ImageEncoder;

/// The colour a mask is drawn in over the picture.
pub const MASK_TINT: [u8; 3] = [255, 60, 110];
pub const MASK_ALPHA: f32 = 0.5;

pub fn fnv64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in bytes {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// What kind of picture encoded bytes are, as a MIME type and a file extension.
pub fn kind_of(bytes: &[u8]) -> (&'static str, &'static str) {
    if bytes.starts_with(b"\x89PNG") {
        ("image/png", "png")
    } else if bytes.starts_with(&[0xFF, 0xD8]) {
        ("image/jpeg", "jpg")
    } else if bytes.len() > 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        ("image/webp", "webp")
    } else if bytes.starts_with(b"GIF8") {
        ("image/gif", "gif")
    } else if bytes.starts_with(b"BM") {
        ("image/bmp", "bmp")
    } else {
        ("application/octet-stream", "bin")
    }
}

pub fn data_url(bytes: &[u8]) -> String {
    format!("data:{};base64,{}", kind_of(bytes).0, base64_simd::STANDARD.encode_to_string(bytes))
}

pub fn png_rgba(w: u32, h: u32, px: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let _ = image::codecs::png::PngEncoder::new_with_quality(Cursor::new(&mut out), image::codecs::png::CompressionType::Fast, image::codecs::png::FilterType::Adaptive).write_image(px, w, h, image::ExtendedColorType::Rgba8);
    out
}

pub fn png_gray(w: u32, h: u32, px: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let _ = image::codecs::png::PngEncoder::new_with_quality(Cursor::new(&mut out), image::codecs::png::CompressionType::Fast, image::codecs::png::FilterType::Adaptive).write_image(px, w, h, image::ExtendedColorType::L8);
    out
}

// ---------------------------------------------------------------- painting

/// The size a canvas for a picture of `natural` size gets: its own, at most `max` on the longer side.
pub fn canvas_size(natural: (u32, u32), max: u32) -> (u32, u32) {
    let (w, h) = (natural.0.max(1), natural.1.max(1));
    let k = (max as f32 / w.max(h) as f32).min(1.0);
    (((w as f32 * k).round() as u32).max(1), ((h as f32 * k).round() as u32).max(1))
}

/// A rectangle of the canvas, `(x, y, w, h)`, clipped to it.
pub type Dirty = (u32, u32, u32, u32);

fn dab_bounds(w: u32, h: u32, cx: f32, cy: f32, r: f32) -> Option<Dirty> {
    let x0 = (cx - r - 1.0).floor().max(0.0) as i64;
    let y0 = (cy - r - 1.0).floor().max(0.0) as i64;
    let x1 = ((cx + r + 1.0).ceil() as i64).min(w as i64);
    let y1 = ((cy + r + 1.0).ceil() as i64).min(h as i64);
    (x1 > x0 && y1 > y0).then_some((x0 as u32, y0 as u32, (x1 - x0) as u32, (y1 - y0) as u32))
}

/// Stamps a round brush of radius `r` at (cx, cy): mask values go to `value` (with a one-pixel soft edge).
pub fn dab_mask(px: &mut [u8], w: u32, h: u32, cx: f32, cy: f32, r: f32, value: u8) -> Option<Dirty> {
    let d = dab_bounds(w, h, cx, cy, r)?;
    for y in d.1..d.1 + d.3 {
        for x in d.0..d.0 + d.2 {
            let dist = ((x as f32 + 0.5 - cx).powi(2) + (y as f32 + 0.5 - cy).powi(2)).sqrt();
            let cover = (r + 0.5 - dist).clamp(0.0, 1.0);
            if cover <= 0.0 {
                continue;
            }
            let p = &mut px[(y * w + x) as usize];
            let v = *p as f32 + (value as f32 - *p as f32) * cover;
            *p = v.round() as u8;
        }
    }
    Some(d)
}

/// Stamps along a stroke from `a` to `b`, a dab every third of the radius.
pub fn stroke(a: (f32, f32), b: (f32, f32), r: f32, mut dab: impl FnMut(f32, f32) -> Option<Dirty>) -> Option<Dirty> {
    let len = ((b.0 - a.0).powi(2) + (b.1 - a.1).powi(2)).sqrt();
    let n = ((len / (r / 3.0).max(0.5)).ceil() as usize).max(1);
    let mut out: Option<Dirty> = None;
    for i in 0..=n {
        let t = i as f32 / n as f32;
        if let Some(d) = dab(a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t) {
            out = Some(match out {
                None => d,
                Some(o) => union(o, d),
            });
        }
    }
    out
}

pub fn union(a: Dirty, b: Dirty) -> Dirty {
    let x0 = a.0.min(b.0);
    let y0 = a.1.min(b.1);
    let x1 = (a.0 + a.2).max(b.0 + b.2);
    let y1 = (a.1 + a.3).max(b.1 + b.3);
    (x0, y0, x1 - x0, y1 - y0)
}

/// What a mask region looks like on screen: the tint at half strength where painted.
pub fn mask_overlay(px: &[u8], w: u32, d: Dirty) -> Vec<u8> {
    let mut out = Vec::with_capacity((d.2 * d.3 * 4) as usize);
    for y in d.1..d.1 + d.3 {
        for x in d.0..d.0 + d.2 {
            let v = px[(y * w + x) as usize] as f32 / 255.0;
            out.extend_from_slice(&[MASK_TINT[0], MASK_TINT[1], MASK_TINT[2], (v * MASK_ALPHA * 255.0).round() as u8]);
        }
    }
    out
}

/// A mask from a picture's transparency: transparent = regenerate. None when the picture is opaque.
pub fn mask_from_alpha(bytes: &[u8], w: u32, h: u32) -> Option<Vec<u8>> {
    let img = image::load_from_memory(bytes).ok()?.to_rgba8();
    if img.pixels().all(|p| p[3] == 255) {
        return None;
    }
    let img = image::imageops::resize(&img, w, h, image::imageops::FilterType::Triangle);
    Some(img.pixels().map(|p| 255 - p[3]).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn brush_strokes_paint_and_erase() {
        let (w, h) = (64u32, 32u32);
        let mut m = vec![0u8; (w * h) as usize];
        let d = stroke((4.0, 16.0), (60.0, 16.0), 4.0, |x, y| dab_mask(&mut m, w, h, x, y, 4.0, 255)).unwrap();
        assert!(d.0 <= 1 && d.0 + d.2 >= 63);
        assert_eq!(m[(16 * w + 30) as usize], 255);
        assert_eq!(m[(2 * w + 30) as usize], 0);
        dab_mask(&mut m, w, h, 30.0, 16.0, 3.0, 0);
        assert_eq!(m[(16 * w + 30) as usize], 0);
    }

    #[test]
    fn kinds_by_magic() {
        let png = png_rgba(2, 2, &[0; 16]);
        assert_eq!(kind_of(&png).1, "png");
    }
}
