//! Pixel work done on this machine: painting masks and colour maps, making a colour-region map or a depth map ready from
//! a picture, encoding what a request carries.

use std::io::Cursor;

use image::ImageEncoder;

/// The colours a mask is drawn in over its picture: the first, unless the picture is of that colour itself ([`tint_over`]).
pub const MASK_TINTS: [[u8; 3]; 3] = [[255, 60, 110], [40, 210, 110], [60, 130, 255]];
pub const MASK_ALPHA: f32 = 0.6;

/// The colour a mask stands out in from a picture of these colours, wherever it is painted: the first of them all but a tenth of the
/// picture is far enough from, else the one furthest from it.
pub fn tint_over(colours: &[[u8; 3]]) -> [u8; 3] {
    const FAR: f32 = 110.0;
    let far = |t: &[u8; 3]| {
        // (as the eye weighs them, about: `redmean`)
        let mut d: Vec<f32> = colours
            .iter()
            .map(|c| {
                let [dr, dg, db] = [0, 1, 2].map(|i| f32::from(t[i]) - f32::from(c[i]));
                let r = (f32::from(t[0]) + f32::from(c[0])) * 0.5 / 256.0;
                ((2.0 + r) * dr * dr + 4.0 * dg * dg + (3.0 - r) * db * db).sqrt() * 0.5
            })
            .collect();
        let at = d.len() / 10;
        if d.is_empty() { f32::MAX } else { *d.select_nth_unstable_by(at, f32::total_cmp).1 }
    };
    let all = MASK_TINTS.map(|t| (far(&t), t));
    all.into_iter().find(|(d, _)| *d >= FAR).or_else(|| all.into_iter().max_by(|a, b| a.0.total_cmp(&b.0))).map_or(MASK_TINTS[0], |(_, t)| t)
}

/// A hash of a short text (keys, names).
pub fn fnv64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in bytes {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// A hash of a large buffer (pixels, files): 64 bytes a step in four independent lanes of folded 128-bit multiplies (as
/// wyhash), about as fast as memory can be read, where FNV takes a dependent multiply per byte. For cache keys and file
/// names; not for what an adversary picks.
pub fn hash64(bytes: &[u8]) -> u64 {
    const K: [u64; 6] = [0xa076_1d64_78bd_642f, 0xe703_7ed1_a0b4_28db, 0x8ebc_6af0_9c88_c6e3, 0x5899_65cc_7537_4cc3, 0x1d8e_4e27_c47d_124f, 0x9e37_79b9_7f4a_7c15];
    #[inline(always)]
    fn mix(a: u64, b: u64) -> u64 {
        let r = u128::from(a) * u128::from(b);
        (r as u64) ^ ((r >> 64) as u64)
    }
    #[inline(always)]
    fn word(b: &[u8], at: usize) -> u64 {
        u64::from_le_bytes(b[at..at + 8].try_into().unwrap_or([0; 8]))
    }
    let mut lane = [K[0], K[1], K[2], K[3]];
    let mut blocks = bytes.chunks_exact(64);
    for b in &mut blocks {
        for (i, l) in lane.iter_mut().enumerate() {
            *l ^= mix(word(b, i * 16) ^ K[i], word(b, i * 16 + 8) ^ *l);
        }
    }
    let rest = blocks.remainder();
    let mut tail = [0u8; 64];
    tail[..rest.len()].copy_from_slice(rest);
    let mut h = mix(lane[0] ^ lane[2].rotate_left(29), lane[1] ^ lane[3].rotate_left(41) ^ K[4]);
    for at in (0..rest.len().div_ceil(16)).map(|i| i * 16) {
        h ^= mix(word(&tail, at) ^ K[4], word(&tail, at + 8) ^ h);
    }
    mix(h ^ K[5], bytes.len() as u64 ^ K[0])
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
        match crate::formats::sniff(bytes) {
            Some("avif") => ("image/avif", "avif"),
            Some("heic") => ("image/heic", "heic"),
            Some("jxl") => ("image/jxl", "jxl"),
            Some("tif") => ("image/tiff", "tif"),
            Some("ico") => ("image/x-icon", "ico"),
            Some("jp2") => ("image/jp2", "jp2"),
            _ => ("application/octet-stream", "bin"),
        }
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

/// A round brush of radius `r` drawn in a straight line from `a` to `b`: the mask is 255 there (`on`), else 0, with an edge a pixel soft. Drawn
/// over again it stays as it is. What it touched.
#[allow(clippy::too_many_arguments)]
pub fn stroke_mask(px: &mut [u8], w: u32, h: u32, a: (f32, f32), b: (f32, f32), r: f32, on: bool) -> Option<Dirty> {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let len = dx.hypot(dy);
    let (ux, uy) = if len > 1e-3 { (dx / len, dy / len) } else { (0.0, 0.0) };
    // The part of the row at `y` nearer than `r` to the line (it is round at both ends, and so one piece).
    let reach = |y: f32, r: f32| -> Option<(f32, f32)> {
        let mut out: Option<(f32, f32)> = None;
        let mut add = |lo: f32, hi: f32| {
            if hi > lo {
                out = Some(out.map_or((lo, hi), |(l, h): (f32, f32)| (l.min(lo), h.max(hi))));
            }
        };
        for (cx, cy) in [a, b] {
            let q = r * r - (y - cy) * (y - cy);
            if q > 0.0 {
                add(cx - q.sqrt(), cx + q.sqrt());
            }
        }
        if ux != 0.0 || uy != 0.0 {
            // (beside the line: |across| < r, and 0 < along < len)
            let (mut lo, mut hi) = (f32::NEG_INFINITY, f32::INFINITY);
            for (k, c, least, most) in [(-uy, (y - a.1) * ux + a.0 * uy, -r, r), (ux, (y - a.1) * uy - a.0 * ux, 0.0, len)] {
                if k.abs() < 1e-6 {
                    if c <= least || c >= most {
                        return out;
                    }
                    continue;
                }
                let (p, q) = ((least - c) / k, (most - c) / k);
                (lo, hi) = (lo.max(p.min(q)), hi.min(p.max(q)));
            }
            add(lo, hi);
        }
        out
    };
    let far = r + 0.5;
    let y0 = ((a.1.min(b.1) - far).floor().max(0.0)) as i64;
    let y1 = ((a.1.max(b.1) + far).ceil() as i64).min(i64::from(h));
    let (mut left, mut right, mut top, mut bottom) = (w, 0, h, 0);
    for y in y0..y1 {
        let cy = y as f32 + 0.5;
        let Some((lo, hi)) = reach(cy, far) else { continue };
        // (the pixels whose middle is in)
        let x0 = ((lo - 0.5).ceil().max(0.0)) as i64;
        let x1 = ((hi - 0.5).floor() as i64 + 1).min(i64::from(w));
        if x1 <= x0 {
            continue;
        }
        let row = &mut px[(y as usize * w as usize)..][..w as usize];
        // (all of the way under the brush)
        let (s0, s1) = match reach(cy, r - 0.5) {
            Some((lo, hi)) => ((((lo - 0.5).ceil()) as i64).clamp(x0, x1), ((hi - 0.5).floor() as i64 + 1).clamp(x0, x1)),
            None => (x1, x1),
        };
        let (s0, s1) = if s1 > s0 { (s0, s1) } else { (x1, x1) };
        row[s0 as usize..s1 as usize].fill(if on { 255 } else { 0 });
        for x in (x0..s0).chain(s1..x1) {
            let (qx, qy) = (x as f32 + 0.5 - a.0, cy - a.1);
            let t = (qx * ux + qy * uy).clamp(0.0, len);
            let cover = ((far - (qx - ux * t).hypot(qy - uy * t)).clamp(0.0, 1.0) * 255.0).round() as u8;
            let v = &mut row[x as usize];
            *v = if on { (*v).max(cover) } else { (*v).min(255 - cover) };
        }
        (left, right) = (left.min(x0 as u32), right.max(x1 as u32));
        (top, bottom) = (top.min(y as u32), y as u32 + 1);
    }
    (right > left && bottom > top).then(|| (left, top, right - left, bottom - top))
}

/// A part of one picture (a byte a pixel, `w` wide) into another of its size.
pub fn copy_part(from: &[u8], to: &mut [u8], w: u32, (x, y, dw, dh): Dirty) {
    for row in y..y + dh {
        let at = (row * w + x) as usize..(row * w + x + dw) as usize;
        to[at.clone()].copy_from_slice(&from[at]);
    }
}

pub fn union_of(a: Option<Dirty>, b: Option<Dirty>) -> Option<Dirty> {
    match (a, b) {
        (Some(a), Some(b)) => Some(union(a, b)),
        (a, b) => a.or(b),
    }
}

pub fn union(a: Dirty, b: Dirty) -> Dirty {
    let x0 = a.0.min(b.0);
    let y0 = a.1.min(b.1);
    let x1 = (a.0 + a.2).max(b.0 + b.2);
    let y1 = (a.1 + a.3).max(b.1 + b.3);
    (x0, y0, x1 - x0, y1 - y0)
}

/// What a mask region looks like on screen: the tint where painted.
pub fn mask_overlay(px: &[u8], w: u32, d: Dirty, tint: [u8; 3]) -> Vec<u8> {
    // (the pixel of each mask value worked out once, then stored whole)
    let pixel: [[u8; 4]; 256] = std::array::from_fn(|v| [tint[0], tint[1], tint[2], (v as f32 * MASK_ALPHA).round() as u8]);
    let mut out = vec![0u8; (d.2 * d.3 * 4) as usize];
    for (y, row_out) in (d.1..d.1 + d.3).zip(out.chunks_exact_mut((d.2 * 4).max(1) as usize)) {
        let row = &px[(y * w + d.0) as usize..(y * w + d.0 + d.2) as usize];
        for (o, &v) in row_out.chunks_exact_mut(4).zip(row) {
            o.copy_from_slice(&pixel[v as usize]);
        }
    }
    out
}

/// A mask from a picture's transparency: transparent = regenerate. None when the picture is opaque.
pub fn mask_from_alpha(bytes: &[u8], w: u32, h: u32) -> Option<Vec<u8>> {
    let img = crate::decode::decode(bytes).ok()?;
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
        let d = stroke_mask(&mut m, w, h, (4.0, 16.0), (60.0, 16.0), 4.0, true).unwrap();
        assert!(d.0 <= 1 && d.0 + d.2 >= 63);
        assert_eq!(m[(16 * w + 30) as usize], 255);
        assert_eq!(m[(2 * w + 30) as usize], 0);
        stroke_mask(&mut m, w, h, (30.0, 16.0), (30.0, 16.0), 3.0, false);
        assert_eq!(m[(16 * w + 30) as usize], 0);
        // (off the picture: nothing)
        assert!(stroke_mask(&mut m, w, h, (-20.0, 16.0), (-9.0, 16.0), 4.0, true).is_none());
        assert!(stroke_mask(&mut m, w, h, (10.0, 90.0), (20.0, 80.0), 4.0, true).is_none());
    }

    /// Every pixel is as near to full as its middle is to the line, whatever way that runs: against the same worked out pixel by pixel.
    #[test]
    fn a_stroke_covers_what_is_near_its_line() {
        let (w, h) = (97u32, 61u32);
        let lines = [((10.3, 20.7), (10.3, 20.7), 6.2), ((50.0, 30.0), (50.0, 30.0), 0.5), ((90.9, 1.1), (3.0, 55.5), 13.0), ((5.0, 40.0), (92.0, 40.0), 3.3), ((40.25, 5.0), (40.25, 58.0), 2.0), ((-10.0, -10.0), (120.0, 70.0), 7.5), ((20.0, 20.0), (20.4, 20.1), 5.0), ((48.0, 30.0), (49.0, 31.0), 90.0)];
        for (a, b, r) in lines {
            let mut m = vec![0u8; (w * h) as usize];
            let d = stroke_mask(&mut m, w, h, a, b, r, true).unwrap();
            let (abx, aby) = (b.0 - a.0, b.1 - a.1);
            for y in 0..h {
                for x in 0..w {
                    let (px, py) = (x as f32 + 0.5 - a.0, y as f32 + 0.5 - a.1);
                    let t = ((px * abx + py * aby) / (abx * abx + aby * aby).max(1e-9)).clamp(0.0, 1.0);
                    let cover = (r + 0.5 - (px - abx * t).hypot(py - aby * t)).clamp(0.0, 1.0) * 255.0;
                    let got = f32::from(m[(y * w + x) as usize]);
                    assert!((got - cover).abs() <= 1.0, "{a:?} {b:?} {r}: at {x}, {y} {got}, not {cover}");
                    let inside = (d.0..d.0 + d.2).contains(&x) && (d.1..d.1 + d.3).contains(&y);
                    assert!(got == 0.0 || inside, "what it says it touched has all of it");
                }
            }
            let once = m.clone();
            stroke_mask(&mut m, w, h, a, b, r, true);
            assert!(m == once, "drawn over again it is as it was");
            stroke_mask(&mut m, w, h, a, b, r, false);
            assert!(m.iter().zip(&once).all(|(now, was)| *now <= 255 - was));
        }
    }

    #[test]
    fn the_overlay_is_the_tint_where_painted() {
        let (w, h) = (40u32, 30u32);
        let m: Vec<u8> = (0..w * h).map(|i| (i * 7 % 256) as u8).collect();
        let t = MASK_TINTS[1];
        let part = mask_overlay(&m, w, (5, 7, 30, 20), t);
        assert_eq!(part.len(), 30 * 20 * 4);
        let v = m[(7 * w + 5) as usize];
        assert_eq!(part[..4], [t[0], t[1], t[2], (f32::from(v) * MASK_ALPHA).round() as u8]);
    }

    #[test]
    fn a_mask_is_of_a_colour_the_picture_is_not() {
        let of = |c: [u8; 3]| tint_over(&vec![c; 100]);
        for grey in [0u8, 60, 128, 200, 255] {
            assert_eq!(of([grey; 3]), MASK_TINTS[0]);
        }
        assert_eq!(of([90, 140, 90]), MASK_TINTS[0]);
        for pink in [[255, 60, 110], [255, 105, 180], [230, 80, 90], [200, 30, 80]] {
            assert_ne!(of(pink), MASK_TINTS[0], "{pink:?}");
        }
        // a little of it changes nothing, a good part does
        let mix = |n: usize| tint_over(&[vec![[250, 70, 120]; n], vec![[240, 240, 240]; 100 - n]].concat());
        assert_eq!(mix(5), MASK_TINTS[0]);
        assert_ne!(mix(30), MASK_TINTS[0]);
        assert_eq!(tint_over(&[]), MASK_TINTS[0]);
    }

    #[test]
    fn hash_of_large_buffers() {
        let a: Vec<u8> = (0..100_003u32).map(|i| (i.wrapping_mul(2654435761) >> 7) as u8).collect();
        let mut b = a.clone();
        b[77_777] ^= 1;
        assert_ne!(hash64(&a), hash64(&b));
        assert_ne!(hash64(&a[..64]), hash64(&a[..65]));
        assert_ne!(hash64(&[0; 128]), hash64(&[0; 129]));
        assert_ne!(hash64(&[]), hash64(&[0]));
        assert_eq!(hash64(&a), hash64(&a.clone()));
    }

    #[test]
    fn kinds_by_magic() {
        let png = png_rgba(2, 2, &[0; 16]);
        assert_eq!(kind_of(&png).1, "png");
    }
}
