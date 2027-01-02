//! What the canvas's image and mask nodes are made of: resampling, cropping, and ComfyUI's mask operations.
//!
//! Images are RGBA. Masks are grey, 255 = masked ("regenerate this"), 0 = keep: ComfyUI's MASK in 8 bits. Every function
//! returns a new buffer and never panics on odd sizes: requested sizes clamp to 1..=MAX_SIDE, crops and offsets clamp to
//! the source.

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

#[cfg(test)]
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
    let f = filter(m, img.dimensions(), (w, h));
    if f == FilterType::Nearest || img.dimensions() == (side(w), side(h)) || img.pixels().all(|p| p[3] == 255) {
        return resample(img, f, w, h);
    }
    // (a clear pixel has no colour to mix in: each weighs what it covers, or a cutout gets a rim of what is hidden around it. In half the
    // range: where a filter overshoots, colour and cover do so together)
    let weighed = ImageBuffer::from_fn(img.width(), img.height(), |x, y| {
        let [r, g, b, a] = img[(x, y)].0.map(u32::from);
        let by = |c: u32| ((c * a * 128 + 127) / 255) as u16;
        Rgba([by(r), by(g), by(b), (a * 128) as u16])
    });
    let sized: ImageBuffer<Rgba<u16>, Vec<u16>> = imageops::resize(&weighed, side(w), side(h), f);
    RgbaImage::from_fn(sized.width(), sized.height(), |x, y| {
        let [r, g, b, a] = sized[(x, y)].0.map(f32::from);
        let by = |c: f32| if a > 0.0 { to_u8(c / a * 255.0) } else { 0 };
        Rgba([by(r), by(g), by(b), to_u8(a / 128.0)])
    })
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
    let (x, y, cw, ch) = centre_cut((sw, sh), (w, h));
    resize_with(&crop(img, cw, ch, x, y), m, w, h)
}

/// The middle part (x, y, width, height) of a picture that has the ratio of another size: comfy.utils.common_upscale's "center" trims equal
/// amounts off the too-long axis.
pub fn centre_cut((sw, sh): (u32, u32), (w, h): (u32, u32)) -> (u32, u32, u32, u32) {
    let (old, new) = (sw as f64 / sh as f64, w as f64 / h as f64);
    let (mut x, mut y) = (0, 0);
    if old > new {
        x = ((sw as f64 - sw as f64 * (new / old)) / 2.0).round_ties_even() as u32;
    } else if old < new {
        y = ((sh as f64 - sh as f64 * (old / new)) / 2.0).round_ties_even() as u32;
    }
    (x, y, sw.saturating_sub(2 * x).max(1), sh.saturating_sub(2 * y).max(1))
}

// ---------------------------------------------------------------- image ops

/// The w×h window at (x, y): x/y clamp to the last column/row, w/h to what is left of the source (as ImageCrop).
pub fn crop(img: &RgbaImage, w: u32, h: u32, x: u32, y: u32) -> RgbaImage {
    let (sw, sh) = img.dimensions();
    let (x, y) = (x.min(sw.saturating_sub(1)), y.min(sh.saturating_sub(1)));
    imageops::crop_imm(img, x, y, w.max(1).min(sw - x), h.max(1).min(sh - y)).to_image()
}

fn to_u8(v: f32) -> u8 {
    v.round().clamp(0.0, 255.0) as u8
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

// ---------------------------------------------------------------- masks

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
    if expand > 0 { grow_rounds::<true>(mask, expand.unsigned_abs(), tapered_corners) } else { grow_rounds::<false>(mask, expand.unsigned_abs(), tapered_corners) }
}

#[inline(always)]
fn pick<const MAX: bool>(a: u8, b: u8) -> u8 {
    if MAX { a.max(b) } else { a.min(b) }
}

/// `dst[x]` = the pick of `s[x - 1]`, `s[x]`, `s[x + 1]` (those there are).
#[inline(always)]
fn across<const MAX: bool>(dst: &mut [u8], s: &[u8]) {
    let w = s.len();
    if w == 1 {
        dst[0] = s[0];
        return;
    }
    dst[0] = pick::<MAX>(s[0], s[1]);
    dst[w - 1] = pick::<MAX>(s[w - 2], s[w - 1]);
    for (d, ((l, c), r)) in dst[1..w - 1].iter_mut().zip(s[..w - 2].iter().zip(&s[1..w - 1]).zip(&s[2..])) {
        *d = pick::<MAX>(pick::<MAX>(*l, *c), *r);
    }
}

/// The rounds of `grow_mask`, whole rows at a time (a round is a few min/max over rows, which the compiler does sixteen
/// pixels an instruction); a pixel's window is clamped to the picture as before, which for min / max equals reading the
/// edge pixel again.
fn grow_rounds<const MAX: bool>(mask: &GrayImage, rounds: u32, tapered_corners: bool) -> GrayImage {
    let (w, h) = (mask.width() as usize, mask.height() as usize);
    if w == 0 || h == 0 {
        return mask.clone();
    }
    // clamping the window at the edges equals scipy's default reflect mode for a 3×3 footprint
    let mut cur = mask.as_raw().clone();
    let mut next = vec![0u8; w * h];
    let mut tmp = vec![0u8; w];
    for _ in 0..rounds {
        let mut changed = false;
        for y in 0..h {
            let (up, mid, down) = (&cur[y.saturating_sub(1) * w..][..w], &cur[y * w..][..w], &cur[(y + 1).min(h - 1) * w..][..w]);
            let out = &mut next[y * w..(y + 1) * w];
            if tapered_corners {
                // self, left, right, up, down
                across::<MAX>(out, mid);
                for (o, (u, d)) in out.iter_mut().zip(up.iter().zip(down)) {
                    *o = pick::<MAX>(*o, pick::<MAX>(*u, *d));
                }
            } else {
                for (t, ((u, m), d)) in tmp.iter_mut().zip(up.iter().zip(mid).zip(down)) {
                    *t = pick::<MAX>(pick::<MAX>(*u, *m), *d);
                }
                across::<MAX>(out, &tmp);
            }
            changed |= out != mid;
        }
        if !changed {
            break; // nothing left to grow or shrink
        }
        std::mem::swap(&mut cur, &mut next);
    }
    GrayImage::from_raw(w as u32, h as u32, cur).unwrap_or_else(|| mask.clone())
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
    GrayImage::from_pixel(side(w), side(h), Luma([to_u8(value.clamp(0.0, 1.0) * 255.0)]))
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

    /// Masks and pictures of noise (with flat runs, so grown regions meet), for checking a rewrite against the original.
    fn noise(w: u32, h: u32, seed: u32) -> Vec<u8> {
        let mut s = seed.wrapping_mul(2654435761) | 1;
        (0..w * h * 4)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                if s % 7 < 3 { 0 } else { (s >> 9) as u8 }
            })
            .collect()
    }

    #[test]
    fn grow_mask_as_before() {
        fn was(mask: &GrayImage, expand: i32, tapered_corners: bool) -> GrayImage {
            let (w, h) = mask.dimensions();
            let pick: fn(u8, u8) -> u8 = if expand > 0 { Ord::max } else { Ord::min };
            let mut cur = mask.clone();
            for _ in 0..expand.unsigned_abs() {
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
                    break;
                }
                cur = next;
            }
            cur
        }
        for (k, (w, h)) in [(37u32, 23u32), (1, 9), (9, 1), (1, 1), (64, 64)].into_iter().enumerate() {
            let px = noise(w, h, k as u32 + 1);
            let sparse = GrayImage::from_fn(w, h, |x, y| Luma([if px[(y * w + x) as usize] > 240 { 255 } else { 0 }]));
            let grey = GrayImage::from_raw(w, h, px[..(w * h) as usize].to_vec()).unwrap();
            for m in [&sparse, &grey] {
                for e in [1, 2, 5, -1, -3, 40, -40] {
                    for t in [false, true] {
                        assert_eq!(grow_mask(m, e, t), was(m, e, t), "{w}x{h} expand {e} tapered {t}");
                    }
                }
            }
        }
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
    }

    /// A cutout keeps its colour to its very edge, whatever the clear pixels around it hold.
    #[test]
    fn a_cutout_is_resized_without_a_rim() {
        let cut = RgbaImage::from_fn(64, 64, |x, y| if (x as f32 - 31.5).hypot(y as f32 - 31.5) < 20.0 { Rgba([200, 60, 20, 255]) } else { Rgba([0, 255, 0, 0]) });
        for m in [Method::Bilinear, Method::Area, Method::Bicubic, Method::Lanczos] {
            for to in [23, 150] {
                let o = scale(&cut, m, to, to, false);
                assert!(o.pixels().filter(|p| p[3] > 3).all(|p| p[0].abs_diff(200) < 3 && p[1].abs_diff(60) < 3 && p[2].abs_diff(20) < 3), "{m:?} {to}");
                assert_eq!((o[(0, 0)][3], o[(to / 2, to / 2)].0), (0, [200, 60, 20, 255]));
            }
        }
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
        let m = GrayImage::from_fn(8, 6, |x, _| Luma([(x * 30) as u8]));
        assert_eq!(mask_to_image(&m)[(3, 2)], Rgba([90, 90, 90, 255]));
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
            }
            let _ = (crop(&img, 0, 0, 9, 9), mask_to_image(&m), invert_mask(&m), grow_mask(&m, -3, true));
            let _ = (threshold_mask(&m, 0.5), fit_mask(&m, 0, 0));
            for op in MASK_OPS {
                let _ = mask_composite(&m, &flat(2, 2, 9), -1, i64::MIN, op);
            }
        }
    }
}
