//! Image decoding, resizing (Lanczos on premultiplied alpha, like PIL for RGBA) and PNG output.

use anyhow::{anyhow, Result};
use image::{imageops::FilterType, DynamicImage, ImageBuffer, ImageDecoder, ImageReader, Rgba, RgbaImage};
use std::io::Cursor;
use std::path::Path;

/// Decode any supported format, honouring the EXIF orientation.
pub fn decode(bytes: &[u8]) -> Result<RgbaImage> {
    let reader = ImageReader::new(Cursor::new(bytes)).with_guessed_format()?;
    let mut decoder = reader.into_decoder()?;
    let orientation = decoder.orientation().ok();
    let mut img = DynamicImage::from_decoder(decoder)?;
    if let Some(o) = orientation {
        img.apply_orientation(o);
    }
    Ok(img.to_rgba8())
}

/// Official `calculate_dimensions`: keep the aspect ratio, area ~= target_area, multiples of 32.
pub fn calc_dims(area: f64, ratio: f64) -> (u32, u32) {
    let w = (area * ratio).sqrt();
    let h = w / ratio;
    let r = |v: f64| ((v / 32.0).round() * 32.0).max(32.0) as u32;
    (r(w), r(h))
}

/// Lanczos3 resize on premultiplied alpha (what PIL does for RGBA), rounded back to 8 bits.
/// Values are kept in [0, 1]: the `image` crate clamps f32 pixels to that range while resampling.
pub fn resize(img: &RgbaImage, w: u32, h: u32) -> RgbaImage {
    if img.width() == w && img.height() == h {
        return img.clone();
    }
    let mut f: ImageBuffer<Rgba<f32>, Vec<f32>> = ImageBuffer::new(img.width(), img.height());
    for (x, y, p) in img.enumerate_pixels() {
        let a = p[3] as f32 / 255.0;
        f.put_pixel(x, y, Rgba([p[0] as f32 / 255.0 * a, p[1] as f32 / 255.0 * a, p[2] as f32 / 255.0 * a, a]));
    }
    let r = image::imageops::resize(&f, w, h, FilterType::Lanczos3);
    let mut out = RgbaImage::new(w, h);
    for (x, y, p) in r.enumerate_pixels() {
        let a = p[3].clamp(0.0, 1.0);
        let un = |c: f32| if a > 1e-6 { (c / a * 255.0).round().clamp(0.0, 255.0) as u8 } else { 0 };
        out.put_pixel(x, y, Rgba([un(p[0]), un(p[1]), un(p[2]), (a * 255.0).round() as u8]));
    }
    out
}

/// Bicubic (Catmull-Rom) resize on premultiplied alpha, for the MOSS-Image text-encoder images (ai-toolkit
/// downsizes them with antialiased bicubic).
pub fn resize_bicubic(img: &RgbaImage, w: u32, h: u32) -> RgbaImage {
    resize_with(img, w, h, FilterType::CatmullRom)
}

/// Nearest-neighbour resize (colour-region maps: the colours are region ids and must not blend).
pub fn resize_nearest(img: &RgbaImage, w: u32, h: u32) -> RgbaImage {
    if img.width() == w && img.height() == h {
        return img.clone();
    }
    image::imageops::resize(img, w, h, FilterType::Nearest)
}

fn resize_with(img: &RgbaImage, w: u32, h: u32, filter: FilterType) -> RgbaImage {
    if img.width() == w && img.height() == h {
        return img.clone();
    }
    let mut f: ImageBuffer<Rgba<f32>, Vec<f32>> = ImageBuffer::new(img.width(), img.height());
    for (x, y, p) in img.enumerate_pixels() {
        let a = p[3] as f32 / 255.0;
        f.put_pixel(x, y, Rgba([p[0] as f32 / 255.0 * a, p[1] as f32 / 255.0 * a, p[2] as f32 / 255.0 * a, a]));
    }
    let r = image::imageops::resize(&f, w, h, filter);
    let mut out = RgbaImage::new(w, h);
    for (x, y, p) in r.enumerate_pixels() {
        let a = p[3].clamp(0.0, 1.0);
        let un = |c: f32| if a > 1e-6 { (c / a * 255.0).round().clamp(0.0, 255.0) as u8 } else { 0 };
        out.put_pixel(x, y, Rgba([un(p[0]), un(p[1]), un(p[2]), (a * 255.0).round() as u8]));
    }
    out
}

// ------------------------------------------------------------------ inpainting masks

/// An inpainting mask as weights in [0, 1] at w x h: mean(R, G, B) x alpha (white = regenerate), resized (triangle
/// filter), grown by `grow` pixels (negative: shrunk), then feathered with a gaussian of sigma `blur` / 2.
pub fn mask_weights(mask: &RgbaImage, w: u32, h: u32, grow: f32, blur: f32) -> Vec<f32> {
    let mut g: ImageBuffer<image::Luma<f32>, Vec<f32>> = ImageBuffer::new(mask.width(), mask.height());
    for (x, y, p) in mask.enumerate_pixels() {
        let v = (p[0] as f32 + p[1] as f32 + p[2] as f32) / (3.0 * 255.0) * (p[3] as f32 / 255.0);
        g.put_pixel(x, y, image::Luma([v]));
    }
    let g = if g.width() == w && g.height() == h { g } else { image::imageops::resize(&g, w, h, FilterType::Triangle) };
    let mut m: Vec<f32> = g.into_raw().into_iter().map(|v| v.clamp(0.0, 1.0)).collect();
    let r = grow.round() as i64;
    if r != 0 {
        m = morph(&m, w as usize, h as usize, r.unsigned_abs() as usize, r > 0);
    }
    if blur > 0.0 {
        m = gaussian(&m, w as usize, h as usize, blur / 2.0);
    }
    m.iter_mut().for_each(|v| *v = v.clamp(0.0, 1.0));
    m
}

/// Square dilation (max) or erosion (min) of radius r, separable.
fn morph(src: &[f32], w: usize, h: usize, r: usize, dilate: bool) -> Vec<f32> {
    let pick = |a: f32, b: f32| if dilate { a.max(b) } else { a.min(b) };
    let mut tmp = vec![0f32; src.len()];
    for y in 0..h {
        for x in 0..w {
            let (lo, hi) = (x.saturating_sub(r), (x + r).min(w - 1));
            let mut v = src[y * w + lo];
            for xx in lo + 1..=hi {
                v = pick(v, src[y * w + xx]);
            }
            tmp[y * w + x] = v;
        }
    }
    let mut out = vec![0f32; src.len()];
    for y in 0..h {
        let (lo, hi) = (y.saturating_sub(r), (y + r).min(h - 1));
        for x in 0..w {
            let mut v = tmp[lo * w + x];
            for yy in lo + 1..=hi {
                v = pick(v, tmp[yy * w + x]);
            }
            out[y * w + x] = v;
        }
    }
    out
}

/// Gaussian blur of sigma `sigma`, approximated by three box blurs (any radius at the same cost; edges clamped).
fn gaussian(src: &[f32], w: usize, h: usize, sigma: f32) -> Vec<f32> {
    if sigma <= 0.0 {
        return src.to_vec();
    }
    // box sizes for 3 passes (Kovesi / Ivan Kutskir "fastest gaussian blur")
    let n = 3.0f32;
    let w_ideal = (12.0 * sigma * sigma / n + 1.0).sqrt();
    let mut wl = w_ideal.floor() as i64;
    if wl % 2 == 0 {
        wl -= 1;
    }
    let wu = wl + 2;
    let m_ideal = (12.0 * sigma * sigma - n * (wl * wl) as f32 - 4.0 * n * wl as f32 - 3.0 * n) / (-4.0 * wl as f32 - 4.0);
    let m = m_ideal.round() as i64;
    let mut cur = src.to_vec();
    for i in 0..3 {
        let size = if i < m { wl } else { wu };
        let r = ((size - 1) / 2).max(0) as usize;
        if r > 0 {
            cur = box_pass(&cur, w, h, r, true);
            cur = box_pass(&cur, w, h, r, false);
        }
    }
    cur
}

/// One box blur of radius r along rows (`horizontal`) or columns, edges clamped.
fn box_pass(src: &[f32], w: usize, h: usize, r: usize, horizontal: bool) -> Vec<f32> {
    let (len, lines) = if horizontal { (w, h) } else { (h, w) };
    let at = |line: usize, i: usize| if horizontal { line * w + i } else { i * w + line };
    let mut out = vec![0f32; src.len()];
    let mut pre = vec![0f64; len + 2 * r + 1];
    for line in 0..lines {
        for k in 0..len + 2 * r {
            let i = (k as i64 - r as i64).clamp(0, len as i64 - 1) as usize;
            pre[k + 1] = pre[k] + src[at(line, i)] as f64;
        }
        let d = (2 * r + 1) as f64;
        for i in 0..len {
            out[at(line, i)] = ((pre[i + 2 * r + 1] - pre[i]) / d) as f32;
        }
    }
    out
}

/// The mask per latent token: the mean of each `cell` x `cell` block, as u8 (255 = regenerate).
pub fn mask_tokens(m: &[f32], w: u32, h: u32, cell: u32) -> Vec<u8> {
    let (w, h, c) = (w as usize, h as usize, cell as usize);
    let (lw, lh) = (w / c, h / c);
    let mut out = Vec::with_capacity(lw * lh);
    for ty in 0..lh {
        for tx in 0..lw {
            let mut acc = 0f32;
            for y in ty * c..(ty + 1) * c {
                for x in tx * c..(tx + 1) * c {
                    acc += m[y * w + x];
                }
            }
            out.push((acc / (c * c) as f32 * 255.0).round().clamp(0.0, 255.0) as u8);
        }
    }
    out
}

/// out = m * generated + (1 - m) * original, per pixel (all four channels).
pub fn composite(img: &mut RgbaImage, orig: &RgbaImage, m: &[f32]) {
    if orig.dimensions() != img.dimensions() || m.len() != (img.width() * img.height()) as usize {
        return;
    }
    for ((p, o), &mv) in img.pixels_mut().zip(orig.pixels()).zip(m) {
        if mv >= 1.0 {
            continue;
        }
        for c in 0..4 {
            p[c] = (mv * p[c] as f32 + (1.0 - mv) * o[c] as f32).round().clamp(0.0, 255.0) as u8;
        }
    }
}

pub fn write_raw(path: &Path, img: &RgbaImage) -> Result<()> {
    std::fs::write(path, img.as_raw())?;
    Ok(())
}

pub fn read_raw(path: &Path, w: u32, h: u32) -> Result<RgbaImage> {
    let data = std::fs::read(path)?;
    RgbaImage::from_raw(w, h, data).ok_or_else(|| anyhow!("raw image {} has wrong size", path.display()))
}

/// PNG with tEXt chunks (e.g. "parameters" = generation settings as JSON).
pub fn encode_png(img: &RgbaImage, texts: &[(&str, String)]) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut buf, img.width(), img.height());
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        for (k, v) in texts {
            enc.add_itxt_chunk(k.to_string(), v.clone())?;
        }
        let mut w = enc.write_header()?;
        w.write_image_data(img.as_raw())?;
    }
    Ok(buf)
}

pub fn encode_png_rgb(w: u32, h: u32, rgb: &[u8]) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut buf, w, h);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        let mut wr = enc.write_header()?;
        wr.write_image_data(rgb)?;
    }
    Ok(buf)
}

// ------------------------------------------------------------------ Ideogram 4.6 snapback

/// RGBA with alpha dropped (PIL's convert("RGB")): every pixel opaque, colour channels kept as stored.
pub fn opaque(img: &RgbaImage) -> RgbaImage {
    let mut o = img.clone();
    for p in o.pixels_mut() {
        p[3] = 255;
    }
    o
}

/// OpenCV GaussianBlur(src, (0, 0), sigma) on a single-channel f32 image: kernel size cvRound(sigma * 8 + 1) | 1,
/// BORDER_REFLECT_101, separable.
fn gaussian_blur(src: &[f32], w: usize, h: usize, sigma: f64) -> Vec<f32> {
    let ks = (((sigma * 8.0 + 1.0).round() as i64) | 1) as usize;
    let r = (ks / 2) as i64;
    let mut k: Vec<f64> = (0..ks as i64).map(|i| (-((i - r) as f64).powi(2) / (2.0 * sigma * sigma)).exp()).collect();
    let s: f64 = k.iter().sum();
    for v in &mut k {
        *v /= s;
    }
    let k: Vec<f32> = k.iter().map(|&v| v as f32).collect();
    let refl = |i: i64, n: i64| -> usize {
        if n == 1 {
            return 0;
        }
        let mut i = i;
        loop {
            if i < 0 {
                i = -i;
            } else if i >= n {
                i = 2 * n - 2 - i;
            } else {
                return i as usize;
            }
        }
    };
    let mut tmp = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut a = 0f32;
            for (j, kv) in k.iter().enumerate() {
                a += kv * src[y * w + refl(x as i64 + j as i64 - r, w as i64)];
            }
            tmp[y * w + x] = a;
        }
    }
    let mut out = vec![0f32; w * h];
    for y in 0..h {
        for (j, kv) in k.iter().enumerate() {
            let yy = refl(y as i64 + j as i64 - r, h as i64);
            let (row, src_row) = (&mut out[y * w..(y + 1) * w], &tmp[yy * w..(yy + 1) * w]);
            for x in 0..w {
                row[x] += kv * src_row[x];
            }
        }
    }
    out
}

/// OpenCV distanceTransform(src, DIST_L2, 5): distance of each pixel to the nearest `zero` pixel, the 5x5 chamfer
/// metric (1, 1.4, 2.1969) in two raster passes.
fn chamfer_5x5(zero: &[bool], w: usize, h: usize) -> Vec<f32> {
    const A: f32 = 1.0;
    const B: f32 = 1.4;
    const C: f32 = 2.1969;
    let big = 1e9f32;
    let (pw, ph) = (w + 4, h + 4);
    let mut d = vec![big; pw * ph];
    for y in 0..h {
        for x in 0..w {
            if zero[y * w + x] {
                d[(y + 2) * pw + x + 2] = 0.0;
            }
        }
    }
    let fwd: [(isize, isize, f32); 8] = [(-2, -1, C), (-2, 1, C), (-1, -2, C), (-1, -1, B), (-1, 0, A), (-1, 1, B), (-1, 2, C), (0, -1, A)];
    for y in 2..h + 2 {
        for x in 2..w + 2 {
            let i = y * pw + x;
            if d[i] == 0.0 {
                continue;
            }
            let mut m = d[i];
            for (dy, dx, c) in fwd {
                let v = d[(y as isize + dy) as usize * pw + (x as isize + dx) as usize] + c;
                m = m.min(v);
            }
            d[i] = m;
        }
    }
    for y in (2..h + 2).rev() {
        for x in (2..w + 2).rev() {
            let i = y * pw + x;
            if d[i] == 0.0 {
                continue;
            }
            let mut m = d[i];
            for (dy, dx, c) in fwd {
                let v = d[(y as isize - dy) as usize * pw + (x as isize - dx) as usize] + c;
                m = m.min(v);
            }
            d[i] = m;
        }
    }
    let mut out = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            out[y * w + x] = d[(y + 2) * pw + x + 2];
        }
    }
    out
}

/// OpenCV dilate(core, getStructuringElement(MORPH_ELLIPSE, (k, k))): per row offset dy, a horizontal span of
/// cvRound(c * sqrt((r^2 - dy^2) / r^2)) around the column.
fn dilate_ellipse(core: &[bool], w: usize, h: usize, k: usize) -> Vec<bool> {
    let r = (k / 2) as i64;
    let span: Vec<i64> = (-r..=r).map(|dy| ((r as f64) * (((r * r - dy * dy) as f64) / (r * r) as f64).sqrt()).round() as i64).collect();
    // distance to the nearest core pixel in the same row
    let mut near = vec![i64::MAX; w * h];
    for y in 0..h {
        let mut last = i64::MIN / 4;
        for x in 0..w {
            if core[y * w + x] {
                last = x as i64;
            }
            near[y * w + x] = x as i64 - last;
        }
        let mut next = i64::MAX / 4;
        for x in (0..w).rev() {
            if core[y * w + x] {
                next = x as i64;
            }
            near[y * w + x] = near[y * w + x].min(next - x as i64);
        }
    }
    let mut out = vec![false; w * h];
    for y in 0..h as i64 {
        for x in 0..w {
            let mut hit = false;
            for (i, dy) in (-r..=r).enumerate() {
                let yy = y + dy;
                if yy < 0 || yy >= h as i64 {
                    continue;
                }
                if near[yy as usize * w + x] <= span[i] {
                    hit = true;
                    break;
                }
            }
            out[y as usize * w + x] = hit;
        }
    }
    out
}

/// sRGB [0, 1] -> CIE L*a*b* (OpenCV COLOR_RGB2Lab on float images: sRGB gamma, D65)
fn rgb_to_lab(r: f32, g: f32, b: f32) -> [f32; 3] {
    let lin = |v: f32| if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) };
    let (r, g, b) = (lin(r), lin(g), lin(b));
    let x = (0.412453 * r + 0.357580 * g + 0.180423 * b) / 0.950456;
    let y = 0.212671 * r + 0.715160 * g + 0.072169 * b;
    let z = (0.019334 * r + 0.119193 * g + 0.950227 * b) / 1.088754;
    let f = |t: f32| if t > 0.008856 { t.cbrt() } else { 7.787 * t + 16.0 / 116.0 };
    let l = if y > 0.008856 { 116.0 * y.cbrt() - 16.0 } else { 903.3 * y };
    [l, 500.0 * (f(x) - f(y)), 200.0 * (f(y) - f(z))]
}

/// CIE L*a*b* -> sRGB (OpenCV COLOR_Lab2RGB on float images), not clipped
fn lab_to_rgb(l: f32, a: f32, b: f32) -> [f32; 3] {
    let y = if l <= 7.9996 { l / 903.3 } else { ((l + 16.0) / 116.0).powi(3) };
    let fy = if y > 0.008856 { y.cbrt() } else { 7.787 * y + 16.0 / 116.0 };
    let finv = |f: f32| if f > 0.206893 { f * f * f } else { (f - 16.0 / 116.0) / 7.787 };
    let x = finv(a / 500.0 + fy) * 0.950456;
    let z = finv(fy - b / 200.0) * 1.088754;
    let r = 3.240479 * x - 1.53715 * y - 0.498535 * z;
    let g = -0.969256 * x + 1.875991 * y + 0.041556 * z;
    let bb = 0.055648 * x - 0.204043 * y + 1.057311 * z;
    let gam = |v: f32| if v <= 0.0031308 { 12.92 * v } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
    [gam(r), gam(g), gam(bb)]
}

/// Ideogram 4.6's diff_snapback (snapback.py: change_thr 15, blur 8, feather 60, shade_match): the pixels of `out`
/// the edit did not change come back from `reference` (same size); a feathered seam, the changed region's shading
/// matched to the reference along a ring around it.
pub fn ideogram_snapback(out: &RgbaImage, reference: &RgbaImage) -> RgbaImage {
    let (w, h) = (out.width() as usize, out.height() as usize);
    let reference = if (reference.width() as usize, reference.height() as usize) != (w, h) {
        resize(&opaque(reference), w as u32, h as u32)
    } else {
        reference.clone()
    };
    let px = |im: &RgbaImage, i: usize, c: usize| im.as_raw()[i * 4 + c] as f32;
    let mut d = vec![0f32; w * h];
    for (i, v) in d.iter_mut().enumerate() {
        *v = ((px(out, i, 0) - px(&reference, i, 0)).abs() + (px(out, i, 1) - px(&reference, i, 1)).abs()
            + (px(out, i, 2) - px(&reference, i, 2)).abs()) / 3.0;
    }
    let d = gaussian_blur(&d, w, h, 8.0);
    let core: Vec<bool> = d.iter().map(|&v| v >= 15.0).collect();
    let dist = chamfer_5x5(&core, w, h);
    let alpha: Vec<f32> = dist.iter().map(|&v| {
        let a = (1.0 - v / 60.0).clamp(0.0, 1.0);
        a * a * (3.0 - 2.0 * a)
    }).collect();
    let mut o: Vec<[f32; 3]> = (0..w * h).map(|i| [px(out, i, 0), px(out, i, 1), px(out, i, 2)]).collect();
    if core.iter().any(|&c| c) {
        let dil = dilate_ellipse(&core, w, h, 121);
        let ring: Vec<usize> = (0..w * h).filter(|&i| dil[i] && !core[i]).collect();
        if ring.len() > 50 {
            let lo: Vec<[f32; 3]> = o.iter().map(|p| rgb_to_lab(p[0] / 255.0, p[1] / 255.0, p[2] / 255.0)).collect();
            let mut shift = [0f64; 3];
            for &i in &ring {
                let r = rgb_to_lab(px(&reference, i, 0) / 255.0, px(&reference, i, 1) / 255.0, px(&reference, i, 2) / 255.0);
                for c in 0..3 {
                    shift[c] += (r[c] - lo[i][c]) as f64;
                }
            }
            for v in &mut shift {
                *v /= ring.len() as f64;
            }
            for (i, p) in o.iter_mut().enumerate() {
                let rgb = lab_to_rgb(lo[i][0] + shift[0] as f32, lo[i][1] + shift[1] as f32, lo[i][2] + shift[2] as f32);
                for c in 0..3 {
                    p[c] = (rgb[c].clamp(0.0, 1.0) * 255.0).round();
                }
            }
        }
    }
    let mut res = RgbaImage::new(w as u32, h as u32);
    for i in 0..w * h {
        let a = alpha[i];
        let px_out = res.get_pixel_mut((i % w) as u32, (i / w) as u32);
        for c in 0..3 {
            let v = px(&reference, i, c) * (1.0 - a) + o[i][c] * a;
            px_out[c] = v.clamp(0.0, 255.0) as u8;  // numpy astype(uint8): truncation
        }
        px_out[3] = 255;
    }
    res
}
