//! Offline image and mask operations for the workflow canvas, one per ComfyUI image/mask node.
//!
//! Images are RGBA; colour operations touch RGB and carry alpha along. Masks are grey, 255 = masked ("regenerate
//! this"), 0 = keep: ComfyUI's MASK in 8 bits. Every function returns a new buffer and never panics on odd sizes:
//! requested sizes clamp to 1..=MAX_SIDE, crops and offsets clamp to the source.

use std::ops::Range;

use image::imageops::{self, FilterType};
use image::{GrayImage, ImageBuffer, Luma, Pixel, Rgba, RgbaImage};

/// The largest side a size request may ask for (ComfyUI's MAX_RESOLUTION).
pub const MAX_SIDE: u32 = 16384;

// ---------------------------------------------------------------- resampling

/// An upscale_method of ComfyUI's scaling nodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Nearest,
    Bilinear,
    Area,
    Bicubic,
    Lanczos,
}

pub const METHODS: [&str; 5] = ["nearest-exact", "bilinear", "area", "bicubic", "lanczos"];

/// The method an upscale_method name means; unknown names are bilinear.
pub fn method(name: &str) -> Method {
    match name {
        "nearest-exact" | "nearest" => Method::Nearest,
        "area" => Method::Area,
        "bicubic" => Method::Bicubic,
        "lanczos" => Method::Lanczos,
        _ => Method::Bilinear,
    }
}

fn filter(m: Method, from: (u32, u32), to: (u32, u32)) -> FilterType {
    match m {
        Method::Nearest => FilterType::Nearest,
        Method::Bilinear => FilterType::Triangle,
        // torch's "area" averages each output pixel's source box. When enlarging that is essentially nearest; when
        // shrinking, Triangle (whose support widens with the ratio) approximates the true box average.
        Method::Area if to.0 >= from.0 && to.1 >= from.1 => FilterType::Nearest,
        Method::Area => FilterType::Triangle,
        Method::Bicubic => FilterType::CatmullRom,
        Method::Lanczos => FilterType::Lanczos3,
    }
}

fn side(v: u32) -> u32 {
    v.clamp(1, MAX_SIDE)
}

/// A side computed in floats, rounded like Python's round (ties to even); negative or NaN gives 1.
fn side_f(v: f64) -> u32 {
    side(v.round_ties_even() as u32)
}

fn resample<P: Pixel<Subpixel = u8> + 'static>(img: &ImageBuffer<P, Vec<u8>>, f: FilterType, w: u32, h: u32) -> ImageBuffer<P, Vec<u8>> {
    imageops::resize(img, side(w), side(h), f)
}

fn resize_with(img: &RgbaImage, m: Method, w: u32, h: u32) -> RgbaImage {
    resample(img, filter(m, img.dimensions(), (w, h)), w, h)
}

/// ImageScale: resize to w×h; a 0 side follows the other's aspect, both 0 keeps the picture; `center_crop` first cuts the source to the target aspect.
pub fn scale(img: &RgbaImage, m: Method, w: u32, h: u32, center_crop: bool) -> RgbaImage {
    let (sw, sh) = img.dimensions();
    let (w, h) = match (w, h) {
        (0, 0) => return img.clone(),
        (0, h) => (side_f(sw as f64 * h as f64 / sh.max(1) as f64), side(h)),
        (w, 0) => (side(w), side_f(sh as f64 * w as f64 / sw.max(1) as f64)),
        (w, h) => (side(w), side(h)),
    };
    if !center_crop || sw == 0 || sh == 0 {
        return resize_with(img, m, w, h);
    }
    // comfy.utils.common_upscale's "center": trim equal amounts off the too-long axis
    let (old, new) = (sw as f64 / sh as f64, w as f64 / h as f64);
    let (mut x, mut y) = (0, 0);
    if old > new {
        x = ((sw as f64 - sw as f64 * (new / old)) / 2.0).round_ties_even() as u32;
    } else if old < new {
        y = ((sh as f64 - sh as f64 * (old / new)) / 2.0).round_ties_even() as u32;
    }
    let cut = crop(img, sw.saturating_sub(2 * x), sh.saturating_sub(2 * y), x, y);
    resize_with(&cut, m, w, h)
}

/// ImageScaleBy: resize both sides by `factor`, rounded, at least 1.
pub fn scale_by(img: &RgbaImage, m: Method, factor: f32) -> RgbaImage {
    let (sw, sh) = img.dimensions();
    let f = factor as f64;
    resize_with(img, m, side_f(sw as f64 * f), side_f(sh as f64 * f))
}

/// ImageScaleToTotalPixels: resize to about `megapixels`·1024² pixels, keeping the aspect.
pub fn scale_to_pixels(img: &RgbaImage, m: Method, megapixels: f32) -> RgbaImage {
    let (sw, sh) = img.dimensions();
    let total = (megapixels as f64 * 1024.0 * 1024.0).floor().max(0.0);
    let k = (total / (sw as f64 * sh as f64).max(1.0)).sqrt();
    resize_with(img, m, side_f(sw as f64 * k), side_f(sh as f64 * k))
}

// ---------------------------------------------------------------- image ops

/// The w×h window at (x, y): x/y clamp to the last column/row, w/h to what is left of the source (as ImageCrop).
fn cut<P: Pixel<Subpixel = u8> + 'static>(img: &ImageBuffer<P, Vec<u8>>, x: u32, y: u32, w: u32, h: u32) -> ImageBuffer<P, Vec<u8>> {
    let (sw, sh) = img.dimensions();
    let (x, y) = (x.min(sw.saturating_sub(1)), y.min(sh.saturating_sub(1)));
    imageops::crop_imm(img, x, y, w.max(1).min(sw - x), h.max(1).min(sh - y)).to_image()
}

/// ImageCrop: the w×h window at (x, y), clamped to the picture.
pub fn crop(img: &RgbaImage, w: u32, h: u32, x: u32, y: u32) -> RgbaImage {
    cut(img, x, y, w, h)
}

/// ImageInvert: RGB inverted, alpha kept.
pub fn invert(img: &RgbaImage) -> RgbaImage {
    let mut out = img.clone();
    for p in out.pixels_mut() {
        for c in &mut p.0[..3] {
            *c = 255 - *c;
        }
    }
    out
}

fn to_u8(v: f32) -> u8 {
    v.round().clamp(0.0, 255.0) as u8
}

fn unit_u8(v: f32) -> u8 {
    to_u8(v * 255.0)
}

/// Mirror an index into 0..n without repeating the edge (torch's "reflect" padding), for any overshoot.
fn reflect(i: i64, n: i64) -> i64 {
    if n == 1 {
        return 0;
    }
    let p = 2 * (n - 1);
    let i = i.rem_euclid(p);
    if i < n { i } else { p - i }
}

/// One separable pass of `taps` (odd length) along rows or columns, with reflected edges.
fn conv(buf: &[[f32; 3]], w: u32, h: u32, taps: &[f32], horizontal: bool) -> Vec<[f32; 3]> {
    let (w, h, r) = (w as i64, h as i64, (taps.len() / 2) as i64);
    let mut out = vec![[0.0; 3]; buf.len()];
    for y in 0..h {
        for x in 0..w {
            let acc = &mut out[(y * w + x) as usize];
            for (i, k) in (-r..=r).zip(taps) {
                let at = if horizontal { y * w + reflect(x + i, w) } else { reflect(y + i, h) * w + x };
                for (a, v) in acc.iter_mut().zip(buf[at as usize]) {
                    *a += k * v;
                }
            }
        }
    }
    out
}

/// The RGB of `img` blurred as ImageBlur/ImageSharpen do: a (2r+1)² gaussian with its taps on linspace(−1, 1), so
/// `sigma` is relative to the radius (pixel sigma = sigma·r), over reflect-padded edges. Separable, so done in 1D.
fn gauss_rgb(img: &RgbaImage, radius: u32, sigma: f32) -> Vec<[f32; 3]> {
    let r = radius.clamp(1, MAX_SIDE) as i64;
    let s = sigma.max(1e-3);
    let taps: Vec<f32> = (-r..=r).map(|i| (-(i as f32 / r as f32).powi(2) / (2.0 * s * s)).exp()).collect();
    let sum: f32 = taps.iter().sum();
    let taps: Vec<f32> = taps.iter().map(|t| t / sum).collect();
    let (w, h) = img.dimensions();
    let px: Vec<[f32; 3]> = img.pixels().map(|p| [p[0] as f32, p[1] as f32, p[2] as f32]).collect();
    conv(&conv(&px, w, h, &taps, true), w, h, &taps, false)
}

/// ImageBlur: gaussian blur of `radius` and (radius-relative) `sigma`; radius 0 = unchanged.
pub fn blur(img: &RgbaImage, radius: u32, sigma: f32) -> RgbaImage {
    if radius == 0 {
        return img.clone();
    }
    let b = gauss_rgb(img, radius, sigma);
    let mut out = img.clone();
    for (p, v) in out.pixels_mut().zip(&b) {
        for (c, v) in p.0.iter_mut().zip(v) {
            *c = to_u8(*v);
        }
    }
    out
}

/// ImageSharpen: unsharp mask, img + 10·alpha·(img − blur(img)), clamped; radius 0 = unchanged.
pub fn sharpen(img: &RgbaImage, radius: u32, sigma: f32, alpha: f32) -> RgbaImage {
    if radius == 0 {
        return img.clone();
    }
    // ComfyUI scales the gaussian by −alpha·10 and puts 1 − sum at the centre, which works out to this.
    let k = alpha * 10.0;
    let b = gauss_rgb(img, radius, sigma);
    let mut out = img.clone();
    for (p, v) in out.pixels_mut().zip(&b) {
        for (c, v) in p.0.iter_mut().zip(v) {
            let o = *c as f32;
            *c = to_u8(o + k * (o - v));
        }
    }
    out
}

pub const BLEND_MODES: [&str; 6] = ["normal", "multiply", "screen", "overlay", "soft_light", "difference"];

/// ImageBlend: `b` blended over `a` in `mode`, mixed in by `factor`; `b` is fitted to `a`'s size (bicubic, centre crop).
pub fn blend(a: &RgbaImage, b: &RgbaImage, factor: f32, mode: &str) -> RgbaImage {
    let fitted;
    let b = if b.dimensions() != a.dimensions() {
        fitted = scale(b, Method::Bicubic, a.width(), a.height(), true);
        &fitted
    } else {
        b
    };
    let op: fn(f32, f32) -> f32 = match mode {
        "multiply" => |a, b| a * b,
        "screen" => |a, b| 1.0 - (1.0 - a) * (1.0 - b),
        "overlay" => |a, b| {
            if a <= 0.5 { 2.0 * a * b } else { 1.0 - 2.0 * (1.0 - a) * (1.0 - b) }
        },
        "soft_light" => |a, b| {
            if b <= 0.5 {
                a - (1.0 - 2.0 * b) * a * (1.0 - a)
            } else {
                let g = if a <= 0.25 { ((16.0 * a - 12.0) * a + 4.0) * a } else { a.sqrt() };
                a + (2.0 * b - 1.0) * (g - a)
            }
        },
        // signed, as in ComfyUI: the final clamp turns b > a into black
        "difference" => |a, b| a - b,
        _ => |_, b| b,
    };
    let mut out = a.clone();
    for (pa, pb) in out.pixels_mut().zip(b.pixels()) {
        for (ca, cb) in pa.0[..3].iter_mut().zip(pb.0) {
            let (x, y) = (*ca as f32 / 255.0, cb as f32 / 255.0);
            *ca = unit_u8((x * (1.0 - factor) + op(x, y) * factor).clamp(0.0, 1.0));
        }
    }
    out
}

/// The part of a `src`-sized buffer placed at (x, y) that lands inside `dest`, as source column and row ranges.
fn overlap(dest: (u32, u32), src: (u32, u32), x: i64, y: i64) -> (Range<u32>, Range<u32>) {
    let span = |d: u32, s: u32, o: i64| {
        let lo = o.saturating_neg().clamp(0, s as i64);
        let hi = (d as i64).saturating_sub(o).clamp(lo, s as i64);
        lo as u32..hi as u32
    };
    (span(dest.0, src.0, x), span(dest.1, src.1, y))
}

/// ImageCompositeMasked: `src` pasted onto `dest` at (x, y), clipped, optionally stretched to `dest` and weighted by `mask`.
pub fn composite(dest: &RgbaImage, src: &RgbaImage, x: i64, y: i64, resize_source: bool, mask: Option<&GrayImage>) -> RgbaImage {
    let stretched;
    let src = if resize_source && src.dimensions() != dest.dimensions() {
        stretched = resample(src, FilterType::Triangle, dest.width(), dest.height());
        &stretched
    } else {
        src
    };
    let mask = mask.map(|m| fit_mask(m, src.width(), src.height()));
    let mut out = dest.clone();
    let (xs, ys) = overlap(dest.dimensions(), src.dimensions(), x, y);
    for sy in ys {
        for sx in xs.clone() {
            let k = mask.as_ref().map_or(1.0, |m| m[(sx, sy)][0] as f32 / 255.0);
            let d = out.get_pixel_mut((x + sx as i64) as u32, (y + sy as i64) as u32);
            for (d, s) in d.0.iter_mut().zip(src[(sx, sy)].0) {
                *d = to_u8(*d as f32 + (s as f32 - *d as f32) * k);
            }
        }
    }
    out
}

/// ImagePadForOutpaint: the picture on a 50% grey canvas grown by the given sides, and a mask of the new area, feathered inward.
pub fn pad_for_outpaint(img: &RgbaImage, left: u32, top: u32, right: u32, bottom: u32, feathering: u32) -> (RgbaImage, GrayImage) {
    let (w, h) = img.dimensions();
    let [l, t, r, b] = [left, top, right, bottom].map(|v| v.min(MAX_SIDE));
    let (nw, nh) = ((w + l + r).max(1), (h + t + b).max(1));
    let mut out = RgbaImage::from_pixel(nw, nh, Rgba([128, 128, 128, 255]));
    imageops::replace(&mut out, img, l as i64, t as i64);
    let mut mask = GrayImage::from_pixel(nw, nh, Luma([255]));
    // As ComfyUI: feather only when 2·feathering fits both sides; the distance to a padded side is the row/column
    // index from the top/left and size − index from the bottom/right; the nearest padded side wins.
    let f = feathering as u64;
    let feather = f > 0 && 2 * f < h as u64 && 2 * f < w as u64;
    for y in 0..h {
        for x in 0..w {
            let d = [(t, y), (b, h - y), (l, x), (r, w - x)].iter().filter(|s| s.0 > 0).map(|s| s.1 as u64).min();
            let v = match d {
                Some(d) if feather && d < f => ((f - d) as f32 / f as f32).powi(2),
                _ => 0.0,
            };
            mask.put_pixel(x + l, y + t, Luma([unit_u8(v)]));
        }
    }
    (out, mask)
}

// ---------------------------------------------------------------- masks

pub const CHANNELS: [&str; 4] = ["red", "green", "blue", "alpha"];

/// ImageToMask: one channel ("red", "green", "blue", "alpha") as a mask; unknown names take red.
pub fn image_to_mask(img: &RgbaImage, channel: &str) -> GrayImage {
    let c = CHANNELS.iter().position(|n| *n == channel).unwrap_or(0);
    GrayImage::from_fn(img.width(), img.height(), |x, y| Luma([img[(x, y)][c]]))
}

/// MaskToImage: the mask as an opaque grey picture.
pub fn mask_to_image(mask: &GrayImage) -> RgbaImage {
    RgbaImage::from_fn(mask.width(), mask.height(), |x, y| {
        let v = mask[(x, y)][0];
        Rgba([v, v, v, 255])
    })
}

/// InvertMask: 255 − mask.
pub fn invert_mask(mask: &GrayImage) -> GrayImage {
    let mut out = mask.clone();
    for p in out.pixels_mut() {
        p[0] = 255 - p[0];
    }
    out
}

/// GrowMask: |expand| rounds of 3×3 grey dilation (expand > 0) or erosion (< 0); `tapered_corners` drops the diagonals.
pub fn grow_mask(mask: &GrayImage, expand: i32, tapered_corners: bool) -> GrayImage {
    let (w, h) = mask.dimensions();
    let pick: fn(u8, u8) -> u8 = if expand > 0 { Ord::max } else { Ord::min };
    let mut cur = mask.clone();
    if w == 0 || h == 0 {
        return cur;
    }
    for _ in 0..expand.unsigned_abs() {
        // clamping the window at the edges equals scipy's default reflect mode for a 3×3 footprint
        let next = GrayImage::from_fn(w, h, |x, y| {
            let mut v = cur[(x, y)][0];
            for ny in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                for nx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    if !(tapered_corners && nx != x && ny != y) {
                        v = pick(v, cur[(nx, ny)][0]);
                    }
                }
            }
            Luma([v])
        });
        if next == cur {
            break; // nothing left to grow or shrink
        }
        cur = next;
    }
    cur
}

fn on(b: bool) -> u8 {
    if b { 255 } else { 0 }
}

/// ThresholdMask: 255 where the mask is above `value` (0..1), else 0.
pub fn threshold_mask(mask: &GrayImage, value: f32) -> GrayImage {
    let mut out = mask.clone();
    for p in out.pixels_mut() {
        p[0] = on(p[0] as f32 > value * 255.0);
    }
    out
}

/// SolidMask: a w×h mask of `value` (0..1).
pub fn solid_mask(value: f32, w: u32, h: u32) -> GrayImage {
    GrayImage::from_pixel(side(w), side(h), Luma([unit_u8(value.clamp(0.0, 1.0))]))
}

pub const MASK_OPS: [&str; 6] = ["multiply", "add", "subtract", "and", "or", "xor"];

/// MaskComposite: `src` placed at (x, y) combined into `dest` by `op` where they overlap; unknown ops multiply.
pub fn mask_composite(dest: &GrayImage, src: &GrayImage, x: i64, y: i64, op: &str) -> GrayImage {
    // multiply/add/subtract on 0..1 values, clamped; and/or/xor on the masks rounded to on/off (> 0.5), as ComfyUI does
    let f: fn(u8, u8) -> u8 = match op {
        "add" => |d, s| d.saturating_add(s),
        "subtract" => |d, s| d.saturating_sub(s),
        "and" => |d, s| on(d >= 128 && s >= 128),
        "or" => |d, s| on(d >= 128 || s >= 128),
        "xor" => |d, s| on((d >= 128) != (s >= 128)),
        _ => |d, s| to_u8(d as f32 * s as f32 / 255.0),
    };
    let mut out = dest.clone();
    let (xs, ys) = overlap(dest.dimensions(), src.dimensions(), x, y);
    for sy in ys {
        for sx in xs.clone() {
            let d = out.get_pixel_mut((x + sx as i64) as u32, (y + sy as i64) as u32);
            d[0] = f(d[0], src[(sx, sy)][0]);
        }
    }
    out
}

/// CropMask: the w×h window at (x, y), clamped like `crop`.
pub fn crop_mask(mask: &GrayImage, x: u32, y: u32, w: u32, h: u32) -> GrayImage {
    cut(mask, x, y, w, h)
}

/// Not a ComfyUI node: a mask resized (bilinear) to w×h, for when a mask and a picture of different sizes meet.
pub fn fit_mask(mask: &GrayImage, w: u32, h: u32) -> GrayImage {
    resample(mask, FilterType::Triangle, w, h)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pic(w: u32, h: u32) -> RgbaImage {
        RgbaImage::from_fn(w, h, |x, y| Rgba([(x * 30) as u8, (y * 40) as u8, ((x + y) * 10) as u8, 255]))
    }

    fn flat(w: u32, h: u32, v: u8) -> GrayImage {
        GrayImage::from_pixel(w, h, Luma([v]))
    }

    fn row(m: &GrayImage, y: u32) -> Vec<u8> {
        (0..m.width()).map(|x| m[(x, y)][0]).collect()
    }

    fn count(m: &GrayImage) -> usize {
        m.pixels().filter(|p| p[0] == 255).count()
    }

    #[test]
    fn methods() {
        assert_eq!(METHODS.map(method), [Method::Nearest, Method::Bilinear, Method::Area, Method::Bicubic, Method::Lanczos]);
        assert_eq!(method("bogus"), Method::Bilinear);
    }

    #[test]
    fn scale_sizes() {
        let img = pic(8, 6);
        assert_eq!(scale(&img, Method::Bilinear, 4, 0, false).dimensions(), (4, 3));
        assert_eq!(scale(&img, Method::Bilinear, 0, 12, false).dimensions(), (16, 12));
        assert_eq!(scale(&img, Method::Lanczos, 0, 0, true), img);
        assert_eq!(scale(&img, Method::Bicubic, 4, 4, true).dimensions(), (4, 4));
        // a square centre crop of 8×6 is columns 1..7
        assert_eq!(scale(&img, Method::Nearest, 6, 6, true), crop(&img, 6, 6, 1, 0));
        // nearest-exact: dst pixel i samples src floor((i + 0.5) / 2)
        let up = scale(&img, Method::Nearest, 16, 12, false);
        assert_eq!((up[(1, 1)], up[(2, 3)], up[(15, 11)]), (img[(0, 0)], img[(1, 1)], img[(7, 5)]));
        assert_eq!(scale_by(&img, Method::Area, 0.5).dimensions(), (4, 3));
        assert_eq!(scale_by(&img, Method::Area, 1.5).dimensions(), (12, 9));
        assert_eq!(scale_by(&img, Method::Nearest, 0.0).dimensions(), (1, 1));
        assert_eq!(scale_to_pixels(&img, Method::Bilinear, 192.0 / 1048576.0).dimensions(), (16, 12));
    }

    #[test]
    fn crop_clamps() {
        let img = pic(8, 6);
        let c = crop(&img, 4, 4, 6, 5);
        assert_eq!(c.dimensions(), (2, 1));
        assert_eq!(c[(0, 0)], img[(6, 5)]);
        let far = crop(&img, 3, 3, 100, 100);
        assert_eq!((far.dimensions(), far[(0, 0)]), ((1, 1), img[(7, 5)]));
        assert_eq!(crop(&img, 0, 100, 2, 1).dimensions(), (1, 5));
        let m = GrayImage::from_fn(8, 6, |x, y| Luma([(x + 8 * y) as u8]));
        let cm = crop_mask(&m, 6, 2, 5, 2);
        assert_eq!(cm.dimensions(), (2, 2));
        assert_eq!(row(&cm, 1), [6 + 24, 7 + 24]);
    }

    #[test]
    fn invert_twice_is_identity() {
        let mut img = pic(8, 6);
        img.put_pixel(0, 0, Rgba([10, 20, 30, 77]));
        let inv = invert(&img);
        assert_eq!(inv[(0, 0)], Rgba([245, 235, 225, 77]));
        assert_eq!(invert(&inv), img);
        assert_eq!(invert_mask(&flat(3, 3, 200)), flat(3, 3, 55));
    }

    #[test]
    fn blur_and_sharpen() {
        let img = pic(8, 6);
        assert_eq!(blur(&img, 0, 1.0), img);
        assert_eq!(sharpen(&img, 0, 1.0, 1.0), img);
        let grey = RgbaImage::from_pixel(9, 9, Rgba([100, 100, 100, 255]));
        assert_eq!(blur(&grey, 3, 1.0), grey);
        assert_eq!(sharpen(&grey, 2, 1.0, 1.0), grey);
        let mut dot = grey.clone();
        dot.put_pixel(4, 4, Rgba([255, 255, 255, 255]));
        // radius 1, sigma 1: 1D taps e^-0.5, 1, e^-0.5 normalised = .274, .452, .274
        let b = blur(&dot, 1, 1.0);
        assert_eq!((b[(4, 4)][0], b[(3, 4)][0], b[(3, 3)][0], b[(2, 4)][0]), (132, 119, 112, 100));
        assert_eq!((b[(5, 4)], b[(4, 3)], b[(4, 5)]), (b[(3, 4)], b[(3, 4)], b[(3, 4)]));
        assert_eq!(b[(4, 4)][3], 255);
        // alpha 0.1 → amount 1: the neighbour goes 100 + (100 − 119.2)
        let s = sharpen(&dot, 1, 1.0, 0.1);
        assert_eq!((s[(3, 4)][0], s[(4, 4)][0], s[(2, 4)][0]), (81, 255, 100));
    }

    #[test]
    fn blend_modes() {
        let a = pic(8, 6);
        let b = RgbaImage::from_fn(8, 6, |x, y| Rgba([(y * 30) as u8, 200, (x * 20) as u8, 255]));
        assert_eq!(blend(&a, &b, 1.0, "normal"), b);
        assert_eq!(blend(&a, &b, 0.0, "multiply"), a);
        assert!(blend(&a, &a, 1.0, "difference").pixels().all(|p| p.0 == [0, 0, 0, 255]));
        let white = RgbaImage::from_pixel(8, 6, Rgba([255; 4]));
        assert_eq!(blend(&a, &white, 1.0, "multiply"), a);
        assert_eq!(blend(&a, &white, 1.0, "screen"), white);
        // soft light under white is g(a): sqrt above 0.25, the cubic below
        let lo = RgbaImage::from_pixel(1, 1, Rgba([64, 0, 255, 255]));
        assert_eq!(blend(&lo, &RgbaImage::from_pixel(1, 1, Rgba([255; 4])), 1.0, "soft_light")[(0, 0)], Rgba([128, 0, 255, 255]));
        // a half mix of black over white is mid grey, alpha from a
        let half = blend(&RgbaImage::from_pixel(1, 1, Rgba([255, 255, 255, 9])), &RgbaImage::from_pixel(1, 1, Rgba([0, 0, 0, 255])), 0.5, "normal");
        assert_eq!(half[(0, 0)], Rgba([128, 128, 128, 9]));
        assert_eq!(blend(&a, &pic(3, 3), 0.5, "overlay").dimensions(), (8, 6));
    }

    #[test]
    fn composite_paste_and_mask() {
        let dest = RgbaImage::from_pixel(8, 6, Rgba([0, 0, 255, 255]));
        let src = pic(4, 4);
        let plain = composite(&dest, &src, 2, 1, false, None);
        assert_eq!((plain[(2, 1)], plain[(5, 4)], plain[(1, 1)], plain[(6, 1)]), (src[(0, 0)], src[(3, 3)], dest[(1, 1)], dest[(6, 1)]));
        assert_eq!(composite(&dest, &src, 2, 1, false, Some(&flat(4, 4, 255))), plain);
        assert_eq!(composite(&dest, &src, 2, 1, false, Some(&flat(4, 4, 0))), dest);
        assert_eq!(composite(&dest, &src, 2, 1, false, Some(&flat(9, 9, 255))), plain);
        // negative offsets clip the source's top-left away
        let neg = composite(&dest, &src, -2, -1, false, None);
        assert_eq!((neg[(0, 0)], neg[(1, 2)], neg[(2, 0)], neg[(0, 3)]), (src[(2, 1)], src[(3, 3)], dest[(2, 0)], dest[(0, 3)]));
        // the bottom-right corner clips too, and a far offset changes nothing
        assert_eq!(composite(&dest, &src, 6, 4, false, None)[(7, 5)], src[(1, 1)]);
        assert_eq!(composite(&dest, &src, 100, -100, false, None), dest);
        let red = RgbaImage::from_pixel(2, 2, Rgba([255, 0, 0, 255]));
        assert_eq!(composite(&dest, &red, 0, 0, false, Some(&flat(2, 2, 128)))[(0, 0)], Rgba([128, 0, 127, 255]));
        let stretched = composite(&dest, &red, 3, 3, true, None);
        assert_eq!((stretched[(2, 2)], stretched[(3, 3)], stretched[(7, 5)]), (dest[(2, 2)], red[(0, 0)], red[(0, 0)]));
    }

    #[test]
    fn pad_for_outpaint_fill_and_mask() {
        let (grey, red) = (Rgba([128, 128, 128, 255]), Rgba([255, 0, 0, 255]));
        let img = RgbaImage::from_pixel(8, 6, red);
        let (out, mask) = pad_for_outpaint(&img, 2, 0, 3, 1, 0);
        assert_eq!((out.dimensions(), mask.dimensions()), ((13, 7), (13, 7)));
        assert_eq!((out[(0, 0)], out[(12, 6)], out[(1, 3)], out[(2, 0)], out[(9, 5)], out[(10, 5)]), (grey, grey, grey, red, red, grey));
        assert_eq!(row(&mask, 0), [255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255]);
        assert_eq!(row(&mask, 6), [255; 13]);
        // feathering 2: left/right/bottom padded, top not; (2/2)² = 255, (1/2)² = 64
        let (_, m) = pad_for_outpaint(&img, 2, 0, 3, 1, 2);
        assert_eq!(row(&m, 0), [255, 255, 255, 64, 0, 0, 0, 0, 0, 64, 255, 255, 255]);
        assert_eq!(row(&m, 2), [255, 255, 255, 64, 0, 0, 0, 0, 0, 64, 255, 255, 255]);
        assert_eq!(row(&m, 5), [255, 255, 255, 64, 64, 64, 64, 64, 64, 64, 255, 255, 255]);
        assert_eq!(row(&m, 6), [255; 13]);
        // an unpadded side does not feather
        let (_, only_top) = pad_for_outpaint(&img, 0, 1, 0, 0, 2);
        assert_eq!((row(&only_top, 1), row(&only_top, 2), row(&only_top, 6)), (vec![255; 8], vec![64; 8], vec![0; 8]));
        // ComfyUI skips feathering wider than half the picture
        let (_, hard) = pad_for_outpaint(&img, 2, 0, 3, 1, 3);
        assert_eq!(row(&hard, 2), row(&mask, 2));
    }

    #[test]
    fn grow_dilates_and_erodes() {
        let mut dot = flat(7, 7, 0);
        dot.put_pixel(3, 3, Luma([255]));
        let square = grow_mask(&dot, 1, false);
        assert_eq!((count(&square), square[(2, 2)][0], square[(4, 4)][0], square[(1, 3)][0]), (9, 255, 255, 0));
        let plus = grow_mask(&dot, 1, true);
        assert_eq!((count(&plus), plus[(2, 2)][0], plus[(3, 2)][0], plus[(4, 3)][0]), (5, 0, 255, 255));
        assert_eq!(count(&grow_mask(&dot, 2, true)), 13);
        assert_eq!(count(&grow_mask(&dot, -1, false)), 0);
        assert_eq!(grow_mask(&square, -1, false), dot);
        assert_eq!(grow_mask(&dot, 0, true), dot);
        let mut corner = flat(4, 4, 0);
        corner.put_pixel(0, 0, Luma([255]));
        assert_eq!(count(&grow_mask(&corner, 1, false)), 4);
        assert_eq!(count(&grow_mask(&dot, 1_000_000, false)), 49);
        // grey values: dilation takes the neighbourhood max
        let mut g = flat(3, 1, 10);
        g.put_pixel(1, 0, Luma([90]));
        assert_eq!(row(&grow_mask(&g, 1, true), 0), [90, 90, 90]);
        assert_eq!(row(&grow_mask(&g, -1, true), 0), [10, 10, 10]);
    }

    #[test]
    fn threshold_and_solid() {
        let m = GrayImage::from_fn(5, 1, |x, _| Luma([[0, 100, 128, 200, 255][x as usize]]));
        assert_eq!(row(&threshold_mask(&m, 0.5), 0), [0, 0, 255, 255, 255]);
        assert_eq!(row(&threshold_mask(&m, 0.0), 0), [0, 255, 255, 255, 255]);
        assert_eq!(row(&threshold_mask(&m, 1.0), 0), [0; 5]);
        assert_eq!(solid_mask(0.5, 3, 2), flat(3, 2, 128));
        assert_eq!(solid_mask(2.0, 0, 0), flat(1, 1, 255));
    }

    #[test]
    fn mask_composite_ops() {
        let (dest, src) = (flat(4, 4, 200), flat(2, 2, 100));
        let at = |op: &str| {
            let o = mask_composite(&dest, &src, 1, 1, op);
            assert_eq!((o[(0, 0)][0], o[(3, 3)][0], o[(1, 2)][0]), (200, 200, o[(2, 2)][0]));
            o[(2, 2)][0]
        };
        assert_eq!(MASK_OPS.map(at), [78, 255, 100, 0, 255, 255]);
        assert_eq!(mask_composite(&dest, &flat(2, 2, 255), 1, 1, "and")[(1, 1)][0], 255);
        assert_eq!(mask_composite(&flat(1, 1, 255), &flat(1, 1, 255), 0, 0, "xor")[(0, 0)][0], 0);
        let neg = mask_composite(&dest, &src, -1, -1, "subtract");
        assert_eq!((neg[(0, 0)][0], neg[(1, 0)][0], neg[(0, 1)][0]), (100, 200, 200));
        assert_eq!(mask_composite(&dest, &src, 9, 0, "add"), dest);
    }

    #[test]
    fn mask_image_round_trip() {
        let img = pic(8, 6);
        let m = image_to_mask(&img, "red");
        assert_eq!(m[(3, 2)][0], 90);
        let back = mask_to_image(&m);
        assert_eq!(back[(3, 2)], Rgba([90, 90, 90, 255]));
        assert_eq!(image_to_mask(&back, "red"), m);
        assert_eq!(CHANNELS.map(|c| image_to_mask(&img, c)[(3, 2)][0]), [90, 80, 50, 255]);
        assert_eq!(fit_mask(&m, 4, 3).dimensions(), (4, 3));
        assert_eq!(fit_mask(&m, 8, 6), m);
    }

    #[test]
    fn odd_sizes_do_not_panic() {
        for (w, h) in [(0, 0), (1, 1), (0, 5), (3, 0), (1, 7), (16, 16)] {
            let (img, m) = (pic(w, h), flat(w, h, 255));
            for name in METHODS {
                assert_eq!(scale(&img, method(name), 0, 3, true).height(), 3);
                let _ = scale(&img, method(name), 4, 9, true);
                let _ = scale_by(&img, method(name), -2.5);
                let _ = scale_to_pixels(&img, method(name), f32::NAN);
            }
            let _ = (crop(&img, 0, 0, 9, 9), invert(&img), blur(&img, 5, 0.0), sharpen(&img, 40, 3.0, 5.0));
            for mode in BLEND_MODES {
                let _ = blend(&img, &pic(2, 2), 0.5, mode);
            }
            let _ = composite(&img, &pic(3, 3), -1, 2, true, Some(&m));
            let _ = composite(&img, &img, i64::MIN, i64::MAX, false, Some(&m));
            let _ = pad_for_outpaint(&img, 1, 0, 0, 2, 4);
            let _ = (image_to_mask(&img, "alpha"), mask_to_image(&m), invert_mask(&m), grow_mask(&m, -3, true));
            let _ = (threshold_mask(&m, 0.5), crop_mask(&m, 5, 5, 0, 0), fit_mask(&m, 0, 0));
            for op in MASK_OPS {
                let _ = mask_composite(&m, &flat(2, 2, 9), -1, i64::MIN, op);
            }
        }
    }
}
