//! What the picture and mask nodes of before did, as it was: what [`super::renew`] puts in their place is held against it.

use image::imageops::{self, FilterType};
use image::{GrayImage, Luma, Rgba, RgbaImage};
use serde_json::Value;

use super::super::super::local::{Nums, cyc, fitted, image_out, images_at, mask_out, masks_at, num_of, parse_color, str_of, via_rgba};
use super::super::super::n_image::{F, Mt, grey_img, mask_f, mask_of, morphology, resize_mask};
use super::super::super::{Data, Op, Params, def};
use crate::ops::{self, MAX_SIDE, Method, crop, fit_mask, method, scale};

const PORTER_DUFF: &[&str] = &["ADD", "CLEAR", "DARKEN", "DST", "DST_ATOP", "DST_IN", "DST_OUT", "DST_OVER", "LIGHTEN", "MULTIPLY", "OVERLAY", "SCREEN", "SRC", "SRC_ATOP", "SRC_IN", "SRC_OUT", "SRC_OVER", "XOR"];

/// What a node of before gave out.
pub fn run(op: Op, p: &Params, ins: &[Option<Data>]) -> Vec<Option<Data>> {
    let nums = Nums::of(def(op), p, ins).unwrap();
    let p = &nums.params(0);
    let images = |i: usize| images_at(ins, i).unwrap();
    let masks = |i: usize| masks_at(ins, i).filter(|v| !v.is_empty());
    let flag = |k: &str| p.get(k).and_then(Value::as_bool).unwrap_or(false);
    let s = |k: &str| str_of(p, k);
    let u = |p: &Params, k: &str| num_of(p, k).max(0.0) as u32;
    let each = |f: &dyn Fn(&RgbaImage, &Params) -> RgbaImage| vec![image_out((0..images(0).len().max(nums.len())).map(|k| f(cyc(&images(0), k), &nums.params(k))).collect())];
    let cut = |img: &RgbaImage, l: u32, t: u32, cw: u32, ch: u32| imageops::crop_imm(img, l, t, cw.min(img.width() - l), ch.min(img.height() - t)).to_image();
    match op {
        Op::Scale | Op::ScaleBy | Op::ScalePixels | Op::ScaleSide | Op::Crop | Op::Pad => {
            let (imgs, m) = (images(0), method(&s("method")));
            let (mut out_i, mut out_m) = (Vec::new(), Vec::new());
            for k in 0..imgs.len().max(nums.len()) {
                let (img, pk) = (cyc(&imgs, k), nums.params(k));
                let num = |key: &str| num_of(&pk, key);
                let u = |key: &str| u(&pk, key);
                let (w, h) = img.dimensions();
                let mask = masks(1).map(|v| fitted(cyc(&v, k), w, h));
                let resize = |x: &RgbaImage| match op {
                    Op::ScaleBy => scale_by(x, m, num("scale_by") as f32),
                    Op::ScalePixels => scale_to_pixels(x, m, num("megapixels") as f32),
                    Op::ScaleSide => scale_by(x, m, num("side").max(1.0) as f32 / x.width().max(x.height()).max(1) as f32),
                    _ => scale(x, m, u("width"), u("height"), flag("crop")),
                };
                match op {
                    Op::Crop => {
                        out_i.push(crop(img, u("width").max(1), u("height").max(1), u("x"), u("y")));
                        let m = mask.unwrap_or_else(|| GrayImage::new(w, h));
                        let (x, y) = (u("x").min(w - 1), u("y").min(h - 1));
                        out_m.push(imageops::crop_imm(&m, x, y, u("width").max(1).min(w - x), u("height").max(1).min(h - y)).to_image());
                    }
                    Op::Pad => {
                        let (padded, mut mm) = pad_for_outpaint(img, u("left"), u("top"), u("right"), u("bottom"), u("feathering"));
                        for (x, y, v) in mask.iter().flat_map(|m| m.enumerate_pixels()) {
                            let q = mm.get_pixel_mut(x + u("left"), y + u("top"));
                            q[0] = q[0].max(v[0]);
                        }
                        out_i.push(padded);
                        out_m.push(mm);
                    }
                    _ => {
                        let r = resize(img);
                        out_m.push(mask.map_or_else(|| GrayImage::new(r.width(), r.height()), |m| fitted(&via_rgba(&m, resize), r.width(), r.height())));
                        out_i.push(r);
                    }
                }
            }
            vec![image_out(out_i), mask_out(out_m)]
        }
        Op::Rotate => {
            let (imgs, turn, flip) = (images(0), ["不转", "顺时针 90°", "180°", "逆时针 90°"].iter().position(|r| *r == s("rotate")).unwrap(), ["不翻", "左右", "上下"].iter().position(|f| *f == s("flip")).unwrap());
            let turned: Vec<RgbaImage> = imgs.iter().map(|i| rotate_flip(i, turn, flip)).collect();
            let with = turned.iter().zip(&imgs).enumerate().map(|(k, (t, i))| masks(1).map_or_else(|| GrayImage::new(t.width(), t.height()), |v| rotate_flip(&fitted(cyc(&v, k), i.width(), i.height()), turn, flip))).collect();
            vec![image_out(turned), mask_out(with)]
        }
        Op::Adjust => each(&|i, p| adjust(i, p)),
        Op::ImgInvert => each(&|i, _| invert(i)),
        Op::ImgBlur => each(&|i, p| blur_f(&F::of(i), u(p, "blur_radius").max(1) as usize, num_of(p, "sigma").max(0.01) as f32).img()),
        Op::ImgSharpen => each(&|i, p| sharpen_f(&F::of(i), u(p, "sharpen_radius").max(1) as usize, num_of(p, "sigma").max(0.01) as f32, num_of(p, "alpha") as f32).img()),
        Op::ResizePad => each(&|img, p| {
            let (tw, th) = (u(p, "target_width").max(1), u(p, "target_height").max(1));
            let (w, h) = (img.width() as f64, img.height() as f64);
            let sc = (tw as f64 / w).min(th as f64 / h);
            let (nw, nh) = (((w * sc) as u32).max(1), ((h * sc) as u32).max(1));
            let r = scale(img, method(&str_of(p, "interpolation")), nw, nh, false);
            let v = if str_of(p, "padding_color") == "黑" { 0 } else { 255 };
            let mut o = RgbaImage::from_pixel(tw, th, Rgba([v, v, v, v]));
            imageops::replace(&mut o, &r, ((tw - nw) / 2) as i64, ((th - nh) / 2) as i64);
            o
        }),
        Op::PadImage => each(&|i, p| pad_image(i, p).unwrap()),
        Op::CenterCrop => each(&|i, p| {
            let (cw, ch) = (u(p, "width").max(1), u(p, "height").max(1));
            cut(i, i.width().saturating_sub(cw) / 2, i.height().saturating_sub(ch) / 2, cw, ch)
        }),
        Op::RandomCrop => each(&|i, p| {
            let (cw, ch) = (u(p, "width").max(1), u(p, "height").max(1));
            let mut rng = Mt::new(num_of(p, "seed").max(0.0) as u64);
            let (ml, mt) = (i.width().saturating_sub(cw), i.height().saturating_sub(ch));
            let l = if ml > 0 { rng.randint(ml + 1) } else { 0 };
            let t = if mt > 0 { rng.randint(mt + 1) } else { 0 };
            cut(i, l, t, cw, ch)
        }),
        Op::CropToMask => {
            let bg = parse_color(&s("background")).unwrap_or([0, 0, 0]);
            each(&|i, p| crop_to_mask(i, &resize_mask(&masks(1).unwrap()[0], i.width(), i.height(), false), u(p, "width") as usize, u(p, "height") as usize, num_of(p, "pad_factor") as f32, num_of(p, "grow_mask") as i32, bg))
        }
        Op::Blend | Op::Composite => {
            let (base, top) = (images(0), images(1));
            let n = base.len().max(top.len()).max(masks(2).map_or(0, |v| v.len())).max(nums.len());
            let one = |k: usize| {
                let (pk, a, b, m) = (nums.params(k), cyc(&base, k), cyc(&top, k), masks(2).map(|v| cyc(&v, k).clone()));
                if op == Op::Composite {
                    return composite(a, b, num_of(&pk, "x") as i64, num_of(&pk, "y") as i64, flag("resize_source"), m.as_ref());
                }
                let mixed = blend(a, b, num_of(&pk, "factor") as f32, &s("blend_mode"));
                let Some(m) = m.map(|m| fitted(&m, a.width(), a.height())) else { return mixed };
                RgbaImage::from_fn(a.width(), a.height(), |x, y| {
                    let t = m[(x, y)][0] as f32 / 255.0;
                    let (pa, pb) = (a[(x, y)], mixed[(x, y)]);
                    Rgba(std::array::from_fn(|c| (pa[c] as f32 * (1.0 - t) + pb[c] as f32 * t).round() as u8))
                })
            };
            vec![image_out((0..n).map(one).collect())]
        }
        Op::PorterDuff => {
            let (src, sa, dst, da) = (images(0), masks(1).unwrap(), images(2), masks(3).unwrap());
            let mode = PORTER_DUFF.iter().position(|m| *m == s("mode")).unwrap();
            let (i, m): (Vec<_>, Vec<_>) = (0..src.len().min(sa.len()).min(dst.len()).min(da.len())).map(|k| porter_duff(&src[k], &sa[k], &dst[k], &da[k], mode)).unzip();
            vec![image_out(i), mask_out(m)]
        }
        Op::Stitch => {
            let (a, b) = (images(0), images(1));
            vec![image_out((0..a.len().max(b.len()).max(nums.len())).map(|k| stitch(cyc(&a, k), cyc(&b, k), &s("side"), flag("match"), u(&nums.params(k), "spacing")).unwrap()).collect())]
        }
        Op::ImageGrid => {
            let (imgs, cols, cw, ch, pad) = (images(0), u(p, "columns").max(1), u(p, "cell_width").max(1), u(p, "cell_height").max(1), u(p, "padding"));
            let rows = (imgs.len() as u32).div_ceil(cols);
            let mut grid = RgbaImage::from_pixel(cols * cw + (cols - 1) * pad, rows * ch + (rows - 1) * pad, Rgba([0, 0, 0, 255]));
            for (i, img) in imgs.iter().enumerate() {
                let mut cell = scale(img, method("lanczos"), cw, ch, false);
                cell.pixels_mut().for_each(|p| p[3] = 255);
                imageops::replace(&mut grid, &cell, i64::from(i as u32 % cols * (cw + pad)), i64::from(i as u32 / cols * (ch + pad)));
            }
            vec![image_out(vec![grid])]
        }
        Op::SplitChannels => {
            let chan = |c: usize| image_out(images(0).iter().map(|i| RgbaImage::from_fn(i.width(), i.height(), |x, y| Rgba([i[(x, y)][c], i[(x, y)][c], i[(x, y)][c], 255]))).collect());
            vec![chan(0), chan(1), chan(2), mask_out(images(0).iter().map(|i| GrayImage::from_fn(i.width(), i.height(), |x, y| Luma([255 - i[(x, y)][3]]))).collect())]
        }
        Op::RgbToYuv => {
            let of = |c: usize| {
                let one = |img: &RgbaImage| {
                    let f = F::with(img, 4);
                    let (r, g, b) = (f.plane(0), f.plane(1), f.plane(2));
                    let y: Vec<f32> = (0..r.len()).map(|i| 0.299 * r[i] + 0.587 * g[i] + 0.114 * b[i]).collect();
                    let cb: Vec<f32> = (0..r.len()).map(|i| (b[i] - y[i]) * 0.564 + 0.5).collect();
                    let cr: Vec<f32> = (0..r.len()).map(|i| (r[i] - y[i]) * 0.713 + 0.5).collect();
                    grey_img(f.w, f.h, [&y, &cb, &cr][c])
                };
                image_out(images(0).iter().map(one).collect())
            };
            vec![of(0), of(1), of(2)]
        }
        Op::YuvToRgb => {
            let one = |k: usize| {
                let mean = |img: &RgbaImage| {
                    let f = F::with(img, 3);
                    (0..f.w * f.h).map(|i| (f.d[i * 3] + f.d[i * 3 + 1] + f.d[i * 3 + 2]) / 3.0).collect::<Vec<f32>>()
                };
                let (a, b, c) = (images(0), images(1), images(2));
                let (py, pu, pv) = (mean(cyc(&a, k)), mean(cyc(&b, k)), mean(cyc(&c, k)));
                let (w, h) = (a[0].width() as usize, a[0].height() as usize);
                let r: Vec<f32> = (0..w * h).map(|i| py[i] + 1.403 * (pv[i] - 0.5)).collect();
                let g: Vec<f32> = (0..w * h).map(|i| py[i] - 0.714 * (pv[i] - 0.5) - 0.344 * (pu[i] - 0.5)).collect();
                let bl: Vec<f32> = (0..w * h).map(|i| py[i] + 1.773 * (pu[i] - 0.5)).collect();
                F::from_planes(w, h, &[r, g, bl]).img()
            };
            vec![image_out((0..images(0).len()).map(one).collect())]
        }
        Op::ImageToMask => {
            let channel = ["亮度", "红", "绿", "蓝", "透明度"].iter().position(|c| *c == s("channel")).unwrap();
            let one = |img: &RgbaImage| GrayImage::from_fn(img.width(), img.height(), |x, y| {
                let q = img[(x, y)];
                Luma([if channel == 0 { (0.299 * q[0] as f32 + 0.587 * q[1] as f32 + 0.114 * q[2] as f32).round() as u8 } else { q[channel - 1] }])
            });
            vec![mask_out(images(0).iter().map(one).collect())]
        }
        Op::ColorToMask => {
            let [r, g, b] = parse_color(&s("color")).unwrap();
            vec![mask_out(images(0).iter().map(|i| GrayImage::from_fn(i.width(), i.height(), |x, y| Luma([if i[(x, y)].0[..3] == [r, g, b] { 255 } else { 0 }]))).collect())]
        }
        Op::MaskToImage => vec![image_out(masks(0).unwrap().iter().map(ops::mask_to_image).collect())],
        Op::MaskBounds => {
            let all = masks(0).unwrap();
            let boxes: Vec<[u32; 4]> = (0..all.len().max(nums.len())).map(|k| mask_bounds(cyc(&all, k), u(&nums.params(k), "padding"))).collect();
            (0..4).map(|c| Some(Data::Number(boxes.iter().map(|b| b[c] as f64).collect()))).collect()
        }
        Op::CropMask => {
            let all = masks(0).unwrap();
            let one = |k: usize| {
                let (p, m) = (nums.params(k), cyc(&all, k));
                let (x, y) = (u(&p, "x").min(m.width()), u(&p, "y").min(m.height()));
                let (w, h) = (u(&p, "width").min(m.width() - x).max(1), u(&p, "height").min(m.height() - y).max(1));
                imageops::crop_imm(m, x.min(m.width() - 1), y.min(m.height() - 1), w, h).to_image()
            };
            vec![mask_out((0..all.len().max(nums.len())).map(one).collect())]
        }
        _ => unreachable!("{op:?}"),
    }
}

/// A side as the scaling nodes rounded it.
fn side_f(v: f64) -> u32 {
    (v.round_ties_even() as u32).clamp(1, MAX_SIDE)
}

/// ImageScaleBy: resize both sides by `factor`, rounded, at least 1.
fn scale_by(img: &RgbaImage, m: Method, factor: f32) -> RgbaImage {
    let (sw, sh) = img.dimensions();
    let f = factor as f64;
    scale(img, m, side_f(sw as f64 * f), side_f(sh as f64 * f), false)
}

/// ImageScaleToTotalPixels: resize to about `megapixels`·1024² pixels, keeping the aspect.
fn scale_to_pixels(img: &RgbaImage, m: Method, megapixels: f32) -> RgbaImage {
    let (sw, sh) = img.dimensions();
    let total = (megapixels as f64 * 1024.0 * 1024.0).floor().max(0.0);
    let k = (total / (sw as f64 * sh as f64).max(1.0)).sqrt();
    scale(img, m, side_f(sw as f64 * k), side_f(sh as f64 * k), false)
}

/// ImageInvert: RGB inverted, alpha kept.
fn invert(img: &RgbaImage) -> RgbaImage {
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

/// One separable pass of `taps` (odd length) along rows or columns, with reflected edges. A row is mirrored into a
/// padded copy once (columns need none: whole rows are read), then each tap is one multiply-add over the whole row: every
/// output still sums its taps in their order, from 0, so the floats are what a tap-by-tap loop gives.
fn conv(buf: &[[f32; 3]], w: u32, h: u32, taps: &[f32], horizontal: bool) -> Vec<[f32; 3]> {
    let (w, h, r) = (w as usize, h as usize, taps.len() / 2);
    let src = buf.as_flattened();
    let mut out = vec![[0.0f32; 3]; buf.len()];
    let dst = out.as_flattened_mut();
    let n = w * 3;
    if n == 0 || h == 0 {
        return out;
    }
    if horizontal {
        let mut pad = vec![0f32; (w + 2 * r) * 3];
        for (row, acc) in src.chunks_exact(n).zip(dst.chunks_exact_mut(n)) {
            for (j, p) in pad.chunks_exact_mut(3).enumerate() {
                let at = reflect(j as i64 - r as i64, w as i64) as usize * 3;
                p.copy_from_slice(&row[at..at + 3]);
            }
            for (k, t) in taps.iter().enumerate() {
                for (a, v) in acc.iter_mut().zip(&pad[k * 3..k * 3 + n]) {
                    *a += t * v;
                }
            }
        }
    } else {
        for (y, acc) in dst.chunks_exact_mut(n).enumerate() {
            for (k, t) in taps.iter().enumerate() {
                let at = reflect(y as i64 + k as i64 - r as i64, h as i64) as usize * n;
                for (a, v) in acc.iter_mut().zip(&src[at..at + n]) {
                    *a += t * v;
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
fn blur(img: &RgbaImage, radius: u32, sigma: f32) -> RgbaImage {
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
fn sharpen(img: &RgbaImage, radius: u32, sigma: f32, alpha: f32) -> RgbaImage {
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

/// ImageBlend: `b` blended over `a` in `mode`, mixed in by `factor`; `b` is fitted to `a`'s size (bicubic, centre crop).
fn blend(a: &RgbaImage, b: &RgbaImage, factor: f32, mode: &str) -> RgbaImage {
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

/// ImageCompositeMasked: `src` pasted onto `dest` at (x, y), clipped, optionally stretched to `dest` and weighted by `mask`.
fn composite(dest: &RgbaImage, src: &RgbaImage, x: i64, y: i64, resize_source: bool, mask: Option<&GrayImage>) -> RgbaImage {
    let stretched;
    let src = if resize_source && src.dimensions() != dest.dimensions() {
        stretched = imageops::resize(src, dest.width(), dest.height(), FilterType::Triangle);
        &stretched
    } else {
        src
    };
    let mask = mask.map(|m| fit_mask(m, src.width(), src.height()));
    let mut out = dest.clone();
    for sy in (0..src.height()).filter(|v| (0..i64::from(dest.height())).contains(&(y + i64::from(*v)))) {
        for sx in (0..src.width()).filter(|v| (0..i64::from(dest.width())).contains(&(x + i64::from(*v)))) {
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
fn pad_for_outpaint(img: &RgbaImage, left: u32, top: u32, right: u32, bottom: u32, feathering: u32) -> (RgbaImage, GrayImage) {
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

/// ComfyUI's gaussian_kernel, one axis: `ks` taps on -1…1 (not pixels), summing to 1.
fn gauss_1d(ks: usize, sigma: f32) -> Vec<f32> {
    let g: Vec<f32> = (0..ks).map(|i| if ks == 1 { 0.0 } else { -1.0 + 2.0 * i as f32 / (ks - 1) as f32 }).map(|x| (-(x * x) / (2.0 * sigma * sigma)).exp()).collect();
    let s: f32 = g.iter().sum();
    g.into_iter().map(|v| v / s).collect()
}

/// A separable filter, tap by tap.
fn separable(f: &F, taps: &[f32]) -> F {
    let r = (taps.len() / 2) as i64;
    let at = |i: i64, n: usize| reflect(i, n as i64) as usize;
    let mut tmp = F::new(f.w, f.h, f.c, 0.0);
    let mut out = F::new(f.w, f.h, f.c, 0.0);
    for (y, x, c) in (0..f.h).flat_map(|y| (0..f.w).flat_map(move |x| (0..f.c).map(move |c| (y, x, c)))) {
        tmp.set(x, y, c, taps.iter().enumerate().fold(0.0, |s, (k, t)| s + t * f.at(at(x as i64 + k as i64 - r, f.w), y, c)));
    }
    for (y, x, c) in (0..f.h).flat_map(|y| (0..f.w).flat_map(move |x| (0..f.c).map(move |c| (y, x, c)))) {
        out.set(x, y, c, taps.iter().enumerate().fold(0.0, |s, (k, t)| s + t * tmp.at(x, at(y as i64 + k as i64 - r, f.h), c)));
    }
    out
}

/// Image Blur: what every channel (alpha too) is through the gaussian, mirrored at the edges.
fn blur_f(f: &F, radius: usize, sigma: f32) -> F {
    separable(f, &gauss_1d(2 * radius + 1, sigma))
}

/// Image Sharpen: (1 + A)·x − A·blur(x), A = alpha·10, clamped.
fn sharpen_f(f: &F, radius: usize, sigma: f32, alpha: f32) -> F {
    let b = blur_f(f, radius, sigma);
    let a = alpha * 10.0;
    F { d: f.d.iter().zip(&b.d).map(|(x, bl)| ((1.0 + a) * x - a * bl).clamp(0.0, 1.0)).collect(), ..f.clone() }
}

fn porter_duff(src: &RgbaImage, sa: &GrayImage, dst: &RgbaImage, da: &GrayImage, mode: usize) -> (RgbaImage, GrayImage) {
    let (w, h) = dst.dimensions();
    let bicubic = |i: &RgbaImage| ops::scale(i, ops::method("bicubic"), w, h, true);
    let src = if src.dimensions() == (w, h) { src.clone() } else { bicubic(src) };
    let da = if da.dimensions() == (w, h) { da.clone() } else { via_rgba(da, bicubic) };
    let sa = if sa.dimensions() == da.dimensions() { sa.clone() } else { via_rgba(sa, |i| ops::scale(i, ops::method("bicubic"), da.width(), da.height(), true)) };
    let opaque = dst.pixels().all(|p| p[3] == 255);
    let c = if opaque { 3 } else { 4 };
    let (fs, fd) = (F::with(&src, c), F::with(dst, c));
    let mut o = F::new(w as usize, h as usize, c, 0.0);
    let mut m = vec![0f32; (w * h) as usize];
    for i in 0..(w * h) as usize {
        let (x, y) = ((i % w as usize) as u32, (i / w as usize) as u32);
        let a_s = 1.0 - sa[(x, y)][0] as f32 / 255.0;
        let a_d = 1.0 - da[(x, y)][0] as f32 / 255.0;
        let a = match mode {
            0 => (a_s + a_d).clamp(0.0, 1.0),
            1 => 0.0,
            3 => a_d,
            4 => a_s,
            5 | 14 => a_s * a_d,
            6 => (1.0 - a_s) * a_d,
            7 => a_d + (1.0 - a_d) * a_s,
            12 => a_s,
            13 => a_d,
            15 => (1.0 - a_d) * a_s,
            16 => a_s + (1.0 - a_s) * a_d,
            17 => (1.0 - a_d) * a_s + (1.0 - a_s) * a_d,
            _ => a_s + a_d - a_s * a_d,
        };
        for ch in 0..c {
            let s = fs.d[i * c + ch] * a_s;
            let d = fd.d[i * c + ch] * a_d;
            let v = match mode {
                0 => (s + d).clamp(0.0, 1.0),
                1 => 0.0,
                2 => (1.0 - a_d) * s + (1.0 - a_s) * d + (s * a_d).min(d * a_s),
                3 => d,
                4 => a_s * d + (1.0 - a_d) * s,
                5 => d * a_s,
                6 => (1.0 - a_s) * d,
                7 => d + (1.0 - a_d) * s,
                8 => (1.0 - a_d) * s + (1.0 - a_s) * d + (s * a_d).max(d * a_s),
                9 => (1.0 - a_d) * s + (1.0 - a_s) * d + s * d,
                10 => (1.0 - a_d) * s + (1.0 - a_s) * d + if 2.0 * d < a_d { 2.0 * s * d } else { a_s * a_d - 2.0 * (a_s - s) * (a_d - d) },
                11 => s + d - s * d,
                12 => s,
                13 => a_d * s + (1.0 - a_s) * d,
                14 => s * a_d,
                15 => (1.0 - a_d) * s,
                16 => s + (1.0 - a_s) * d,
                _ => (1.0 - a_d) * s + (1.0 - a_s) * d,
            };
            o.d[i * c + ch] = if a > 1e-5 { (v / a).clamp(0.0, 1.0) } else { 0.0 };
        }
        m[i] = 1.0 - a;
    }
    (o.img(), mask_of(w as usize, h as usize, &m))
}

/// Pad Image: by pixels, by a multiplier or to a multiple ; with a colour (feathered into the picture) or
/// mirrored.
fn pad_image(img: &RgbaImage, p: &Params) -> Result<RgbaImage, String> {
    let (w, h) = (img.width() as i64, img.height() as i64);
    let num = |k: &str| num_of(p, k);
    let split = |t: i64| (t / 2, t - t / 2);
    let (l, t, r, b) = match ["按像素", "按倍数放大", "补到倍数"].iter().position(|x| *x == str_of(p, "padding_type")).unwrap_or(0) {
        0 => (num("left") as i64, num("top") as i64, num("right") as i64, num("bottom") as i64),
        1 => {
            let m = num("multiplier");
            let (l, r) = split((w as f64 * m).round_ties_even() as i64 - w);
            let (t, b) = split((h as f64 * m).round_ties_even() as i64 - h);
            (l, t, r, b)
        }
        _ => {
            let k = (num("multiple") as i64).max(1);
            let (l, r) = split((-w).rem_euclid(k));
            let (t, b) = split((-h).rem_euclid(k));
            (l, t, r, b)
        }
    };
    if l == 0 && t == 0 && r == 0 && b == 0 {
        return Ok(img.clone());
    }
    let (nw, nh) = (w + l + r, h + t + b);
    if nw > ops::MAX_SIDE as i64 || nh > ops::MAX_SIDE as i64 {
        return Err(format!("补出来 {nw} × {nh}，超过 {} 像素", ops::MAX_SIDE));
    }
    if str_of(p, "padding_style") == "镜像" {
        let idx = |i: i64, n: i64| -> u32 {
            let period = (2 * (n - 1)).max(1);
            let m = i.abs() % period;
            (if m < n { m } else { period - m }) as u32
        };
        return Ok(RgbaImage::from_fn(nw as u32, nh as u32, |x, y| img[(idx(x as i64 - l, w), idx(y as i64 - t, h))]));
    }
    // (a colour that does not read is white, as ComfyUI's hex_to_rgb)
    let col = str_of(p, "color");
    let hex = col.trim().trim_start_matches('#');
    let [cr, cg, cb] = if hex.len() == 6 { parse_color(hex).unwrap_or([255, 255, 255]) } else { [255, 255, 255] };
    let fill = [cr as f32 / 255.0, cg as f32 / 255.0, cb as f32 / 255.0, 1.0];
    let f = F::with(img, 4);
    let feather = num("feathering").max(0.0) as i64;
    let w1d = |size: i64, before: i64, after: i64| -> Vec<f32> {
        (0..size)
            .map(|i| {
                let mut d = feather;
                if before > 0 {
                    d = d.min(i);
                }
                if after > 0 {
                    d = d.min(size - 1 - i);
                }
                (((feather - d) as f32) / (feather + 1) as f32).powi(2)
            })
            .collect()
    };
    let (wx, wy) = (w1d(w, l, r), w1d(h, t, b));
    let mut out = RgbaImage::from_pixel(nw as u32, nh as u32, Rgba(fill.map(|v| (v * 255.0).round() as u8)));
    for y in 0..h as usize {
        for x in 0..w as usize {
            let wt = if feather > 0 { wx[x].max(wy[y]) } else { 0.0 };
            let px: [u8; 4] = std::array::from_fn(|c| {
                let a = f.at(x, y, c);
                let v = if wt < 0.5 { a + wt * (fill[c] - a) } else { fill[c] - (fill[c] - a) * (1.0 - wt) };
                (v.clamp(0.0, 1.0) * 255.0).round() as u8
            });
            out.put_pixel((x as i64 + l) as u32, (y as i64 + t) as u32, Rgba(px));
        }
    }
    Ok(out)
}

/// Crop Image to Mask (one picture).
fn crop_to_mask(img: &RgbaImage, m: &GrayImage, width: usize, height: usize, pad: f32, grow: i32, bg: [u8; 3]) -> RgbaImage {
    let (mut w, mut h) = (img.width() as usize, img.height() as usize);
    let mut mk = mask_f(m);
    // (a mask white around the edge and dark in the middle is turned round)
    let border: Vec<f32> = (0..w).map(|x| mk[x]).chain((0..w).map(|x| mk[(h - 1) * w + x])).chain((0..h).map(|y| mk[y * w])).chain((0..h).map(|y| mk[y * w + w - 1])).collect();
    let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len().max(1) as f32;
    let centre: Vec<f32> = (h / 4..h - h / 4).flat_map(|y| (w / 4..w - w / 4).map(move |x| (x, y))).map(|(x, y)| mk[y * w + x]).collect();
    if mean(&border) > 0.5 && mean(&centre) < 0.5 {
        mk.iter_mut().for_each(|v| *v = 1.0 - *v);
    }
    if grow != 0 {
        let k = 2 * grow.unsigned_abs() as usize + 1;
        mk = morphology(&F { w, h, c: 1, d: mk }, usize::from(grow > 0), k).d;
    }
    mk.iter_mut().for_each(|v| {
        if *v < 0.05 {
            *v = 0.0
        }
    });
    let mut img = img.clone();
    let side = width.max(height);
    if w.max(h) > side {
        let s = side as f64 / w.max(h) as f64;
        let (nw, nh) = (((w as f64 * s) as u32).max(1), ((h as f64 * s) as u32).max(1));
        img = ops::scale(&img, ops::method("lanczos"), nw, nh, false);
        let mm = via_rgba(&mask_of(w, h, &mk), |x| ops::scale(x, ops::method("lanczos"), nw, nh, false));
        mk = mask_f(&mm);
        (w, h) = (nw as usize, nh as usize);
    }
    let a8: Vec<u8> = mk.iter().map(|v| (v.clamp(0.0, 1.0) * 255.0) as u8).collect();
    let mut fg: Vec<(usize, usize)> = (0..w * h).filter(|i| a8[*i] > 204).map(|i| (i / w, i % w)).collect();
    if fg.is_empty() {
        let inv: Vec<(usize, usize)> = (0..w * h).filter(|i| 255 - a8[*i] > 204).map(|i| (i / w, i % w)).collect();
        if !inv.is_empty() {
            mk.iter_mut().for_each(|v| *v = 1.0 - *v);
            fg = inv;
        }
    }
    let aspect = width as f64 / height as f64;
    let (x1, y1, x2, y2) = if fg.is_empty() {
        (0i64, 0i64, w as i64, h as i64)
    } else {
        let (ymin, ymax) = (fg.iter().map(|p| p.0).min().unwrap_or(0), fg.iter().map(|p| p.0).max().unwrap_or(0));
        let (xmin, xmax) = (fg.iter().map(|p| p.1).min().unwrap_or(0), fg.iter().map(|p| p.1).max().unwrap_or(0));
        let (cy, cx) = ((ymin + ymax) as f64 / 2.0, (xmin + xmax) as f64 / 2.0);
        let (bw, bh) = ((xmax - xmin + 1) as f64, (ymax - ymin + 1) as f64);
        let pad = pad as f64;
        let (cw, ch) = if bw / bh.max(1.0) >= aspect { ((bw * pad) as i64, (bw / aspect * pad) as i64) } else { ((bh * aspect * pad) as i64, (bh * pad) as i64) };
        let (hw, hh) = ((cw as f64 / 2.0).ceil() as i64, (ch as f64 / 2.0).ceil() as i64);
        let (x1, y1) = ((cx - hw as f64) as i64, (cy - hh as f64) as i64);
        (x1, y1, x1 + 2 * hw, y1 + 2 * hh)
    };
    let f = F::with(&img, 3);
    let bgf = bg.map(|v| v as f32 / 255.0);
    let (cw, ch) = ((x2 - x1).max(1) as usize, (y2 - y1).max(1) as usize);
    let mut out = F::new(cw, ch, 3, 0.0);
    for y in 0..ch {
        for x in 0..cw {
            let (sx, sy) = (x as i64 + x1, y as i64 + y1);
            let inside = sx >= 0 && sy >= 0 && (sx as usize) < w && (sy as usize) < h;
            let (m, px) = if inside { (mk[sy as usize * w + sx as usize], [f.at(sx as usize, sy as usize, 0), f.at(sx as usize, sy as usize, 1), f.at(sx as usize, sy as usize, 2)]) } else { (0.0, [0.0; 3]) };
            for c in 0..3 {
                out.set(x, y, c, (px[c] * m + bgf[c] * (1.0 - m)).clamp(0.0, 1.0));
            }
        }
    }
    ops::scale(&out.img(), ops::method("lanczos"), width as u32, height as u32, false)
}

/// Rotate / Flip: `turn` quarter turns clockwise, then a flip.
fn rotate_flip<P: image::Pixel + 'static>(img: &image::ImageBuffer<P, Vec<P::Subpixel>>, turn: usize, flip: usize) -> image::ImageBuffer<P, Vec<P::Subpixel>> {
    use image::imageops;
    let turned = match turn {
        1 => imageops::rotate90(img),
        2 => imageops::rotate180(img),
        3 => imageops::rotate270(img),
        _ => img.clone(),
    };
    match flip {
        1 => imageops::flip_horizontal(&turned),
        2 => imageops::flip_vertical(&turned),
        _ => turned,
    }
}

/// Stitch: `b` put on `side` (`STITCH_SIDES`) of `a`, `spacing` apart; matched, `b` is scaled to `a`'s height (left /
/// right) or width (up / down). What neither covers is white; the smaller one is centred.
fn stitch(a: &RgbaImage, b: &RgbaImage, side: &str, matched: bool, spacing: u32) -> Result<RgbaImage, String> {
    let across = matches!(side, "右" | "左");
    let b = match (matched, across) {
        (true, true) if b.height() != a.height() => ops::scale(b, ops::method("lanczos"), ((b.width() as f64 * a.height() as f64 / b.height().max(1) as f64).round() as u32).max(1), a.height(), false),
        (true, false) if b.width() != a.width() => ops::scale(b, ops::method("lanczos"), a.width(), ((b.height() as f64 * a.width() as f64 / b.width().max(1) as f64).round() as u32).max(1), false),
        _ => b.clone(),
    };
    let (first, second) = if matches!(side, "左" | "上") { (&b, a) } else { (a, &b) };
    let (w, h) = if across { (first.width() + spacing + second.width(), first.height().max(second.height())) } else { (first.width().max(second.width()), first.height() + spacing + second.height()) };
    if w > ops::MAX_SIDE || h > ops::MAX_SIDE {
        return Err(format!("拼出来 {w} × {h}，超过 {} 像素", ops::MAX_SIDE));
    }
    let mut out = RgbaImage::from_pixel(w, h, image::Rgba([255, 255, 255, 255]));
    let (fx, fy, sx, sy) = if across { (0, (h - first.height()) / 2, first.width() + spacing, (h - second.height()) / 2) } else { ((w - first.width()) / 2, 0, (w - second.width()) / 2, first.height() + spacing) };
    image::imageops::replace(&mut out, first, fx as i64, fy as i64);
    image::imageops::replace(&mut out, second, sx as i64, sy as i64);
    Ok(out)
}

/// Mask Bounds: the box around what a mask covers, `pad` pixels bigger (within the mask): x, y, width, height. An empty
/// mask: all of it.
fn mask_bounds(m: &GrayImage, pad: u32) -> [u32; 4] {
    let (w, h) = m.dimensions();
    let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0u32, 0u32);
    for (x, y, v) in m.enumerate_pixels() {
        if v[0] > 0 {
            (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x + 1), y1.max(y + 1));
        }
    }
    if x0 == u32::MAX {
        return [0, 0, w, h];
    }
    let (x0, y0) = (x0.saturating_sub(pad), y0.saturating_sub(pad));
    let (x1, y1) = ((x1 + pad).min(w), (y1 + pad).min(h));
    [x0, y0, x1 - x0, y1 - y0]
}

/// Adjust: blur, sharpen, brightness, contrast, saturation, invert, in that order (the defaults change nothing).
fn adjust(img: &RgbaImage, p: &Params) -> RgbaImage {
    let num = |k: &str, d: f64| p.get(k).and_then(Value::as_f64).unwrap_or(d) as f32;
    let mut out = img.clone();
    let blur = num("blur", 0.0);
    if blur > 0.0 {
        // (ComfyUI's sigma is relative to the radius: σ = sigma · radius px)
        let radius = (blur * 2.5).ceil().max(1.0) as u32;
        out = self::blur(&out, radius, blur / radius as f32);
    }
    let sharpen = num("sharpen", 0.0);
    if sharpen > 0.0 {
        out = self::sharpen(&out, 2, 0.5, sharpen * 0.1);
    }
    let (b, c, s) = (num("brightness", 0.0), num("contrast", 1.0), num("saturation", 1.0));
    if b != 0.0 || c != 1.0 || s != 1.0 {
        for px in out.pixels_mut() {
            let mut rgb = [px[0] as f32 / 255.0, px[1] as f32 / 255.0, px[2] as f32 / 255.0];
            for v in &mut rgb {
                *v = (*v + b - 0.5) * c + 0.5;
            }
            let grey = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2];
            for v in &mut rgb {
                *v = grey + (*v - grey) * s;
            }
            for (i, v) in rgb.iter().enumerate() {
                px[i] = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
    }
    if p.get("invert").and_then(Value::as_bool).unwrap_or(false) {
        out = invert(&out);
    }
    out
}

