//! Pictures put together: Composite (one over another, by a blend mode or an alpha operator) and Stitch Images (side by side or in a grid).

use image::{GrayImage, Rgba, RgbaImage};

use super::super::local::{LocalOut, Nums, cyc, fitted, imgs_at, imgs_out, mask_out, matching, masks_at, num_of, str_of};
use super::super::{Data, Params};
use super::{choice, fill_of, frame, out, red, resize_mask};
use crate::light::{self, Img, Light};
use crate::ops::{self, MAX_SIDE, Method};

/// The blend modes, called and ordered as Photoshop's, then the alpha operators (Porter and Duff's, as a web canvas has them in one list
/// with the modes).
pub const BLENDS: &[&str] = &[
    "正常", "变暗", "正片叠底", "颜色加深", "线性加深", "变亮", "滤色", "颜色减淡", "线性减淡（添加）", "叠加", "柔光", "强光", "线性光", "差值", "排除", "减去", "划分", "色相", "饱和度", "颜色", "明度", "SRC_IN", "SRC_OUT", "SRC_ATOP", "DST_OVER", "DST_IN", "DST_OUT", "DST_ATOP", "XOR",
];
const OPERATORS: usize = 21;
pub const STITCHES: &[&str] = &["横向", "纵向", "网格"];

// ---------------------------------------------------------------- Composite

/// A mode's colour of a base `x` and what is over it `y`, a channel at a time. (Two only add up: they go past the range, so that a part of
/// the layer adds or takes that part.)
fn channel(mode: usize, x: f32, y: f32) -> f32 {
    let hard = |x: f32, y: f32| if y <= 0.5 { 2.0 * x * y } else { 1.0 - 2.0 * (1.0 - x) * (1.0 - y) };
    match mode {
        1 => x.min(y),
        2 => x * y,
        3 if x >= 1.0 => 1.0,
        3 if y <= 0.0 => 0.0,
        3 => 1.0 - ((1.0 - x) / y).min(1.0),
        4 => x + y - 1.0,
        5 => x.max(y),
        6 => 1.0 - (1.0 - x) * (1.0 - y),
        7 if x <= 0.0 => 0.0,
        7 if y >= 1.0 => 1.0,
        7 => (x / (1.0 - y)).min(1.0),
        8 => x + y,
        9 => if x <= 0.5 { 2.0 * x * y } else { 1.0 - 2.0 * (1.0 - x) * (1.0 - y) },
        10 if y <= 0.5 => x - (1.0 - 2.0 * y) * x * (1.0 - x),
        10 => {
            let g = if x <= 0.25 { ((16.0 * x - 12.0) * x + 4.0) * x } else { x.sqrt() };
            x + (2.0 * y - 1.0) * (g - x)
        }
        11 => hard(x, y),
        12 => (x + 2.0 * y - 1.0).clamp(0.0, 1.0),
        13 => (x - y).abs(),
        14 => x + y - 2.0 * x * y,
        15 => x - y,
        16 if y <= 0.0 => if x <= 0.0 { 0.0 } else { 1.0 },
        16 => (x / y).min(1.0),
        _ => y,
    }
}

type Rgb = [f32; 3];

fn light(c: Rgb) -> f32 {
    0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2]
}

fn with_light(c: Rgb, l: f32) -> Rgb {
    let d = l - light(c);
    let c = c.map(|v| v + d);
    let (low, high) = (c[0].min(c[1]).min(c[2]), c[0].max(c[1]).max(c[2]));
    c.map(|v| {
        let v = if low < 0.0 { l + (v - l) * l / (l - low) } else { v };
        if high > 1.0 { l + (v - l) * (1.0 - l) / (high - l) } else { v }
    })
}

fn colourful(c: Rgb) -> f32 {
    c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2])
}

fn as_colourful(c: Rgb, s: f32) -> Rgb {
    let (low, range) = (c[0].min(c[1]).min(c[2]), colourful(c));
    if range > 0.0 { c.map(|v| (v - low) * s / range) } else { [0.0; 3] }
}

/// A mode's colour of a base and what is over it (the W3C's formulas, which Photoshop's come to).
fn blended(mode: usize, x: Rgb, y: Rgb) -> Rgb {
    match mode {
        17 => with_light(as_colourful(y, colourful(x)), light(x)),
        18 => with_light(as_colourful(x, colourful(y)), light(x)),
        19 => with_light(y, light(x)),
        20 => with_light(x, light(y)),
        _ => std::array::from_fn(|c| channel(mode, x[c], y[c])),
    }
}

/// One pixel of a layer over one of the base. The layer's own transparency and `opacity` are of the layer: what adds or takes away adds or
/// takes that part. `mask` is how much of what comes of it is there.
fn over(base: Rgba<u8>, top: Rgba<u8>, opacity: f32, mask: f32, mode: usize) -> Rgba<u8> {
    let unit = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    let (x, y): (Rgb, Rgb) = (std::array::from_fn(|c| f32::from(base[c]) / 255.0), std::array::from_fn(|c| f32::from(top[c]) / 255.0));
    let (b, a) = (f32::from(base[3]) / 255.0, f32::from(top[3]) / 255.0 * opacity);
    if mode < OPERATORS {
        if a <= 0.0 || mask <= 0.0 {
            // (nothing over nothing has no colour)
            return if base[3] == 0 { Rgba([0; 4]) } else { base };
        }
        let m = blended(mode, x, y);
        if base[3] == 255 {
            let [r, g, bl] = std::array::from_fn(|c| unit(x[c] * (1.0 - mask) + (x[c] * (1.0 - a) + m[c] * a).clamp(0.0, 1.0) * mask));
            return Rgba([r, g, bl, 255]);
        }
        let there = a + b * (1.0 - a);
        let all = b * (1.0 - mask) + there * mask;
        let [r, g, bl] = std::array::from_fn(|c| unit((b * x[c] * (1.0 - mask) + (a * ((1.0 - b) * y[c] + b * m[c]) + b * x[c] * (1.0 - a)).clamp(0.0, there) * mask) / all));
        return Rgba([r, g, bl, unit(all)]);
    }
    let a = a * mask;
    // (how much of the layer stays, and how much of the base)
    let (fa, fb) = parts(mode, a, b);
    let (pa, pb) = (a * fa, b * fb);
    let all = pa + pb;
    if all <= 1e-5 {
        return Rgba([0; 4]);
    }
    let [r, g, bl] = std::array::from_fn(|c| unit((pa * y[c] + pb * x[c]) / all));
    Rgba([r, g, bl, unit(all)])
}

/// The modes that mean something of light, which has no upper end (Photoshop's with 32 bits a channel), and the alpha operators.
fn lights(mode: usize) -> bool {
    matches!(mode, 0 | 1 | 2 | 5 | 8 | 13 | 15 | 16) || mode >= OPERATORS
}

/// [`over`] of light: the same sums, with nothing cut off at 1.
pub(super) fn over_light(base: [f32; 4], top: [f32; 4], opacity: f32, mask: f32, mode: usize) -> [f32; 4] {
    let ([x0, x1, x2, b], [y0, y1, y2, ta]) = (base, top);
    let (x, y) = ([x0, x1, x2], [y0, y1, y2]);
    let a = ta * opacity;
    let done = |c: Rgb, all: f32| [c[0].max(x0.min(0.0)), c[1].max(x1.min(0.0)), c[2].max(x2.min(0.0)), all.clamp(0.0, 1.0)];
    if mode < OPERATORS {
        if a <= 0.0 || mask <= 0.0 {
            return base;
        }
        let m: Rgb = std::array::from_fn(|c| match mode {
            16 => if y[c] <= 0.0 { 0.0 } else { x[c] / y[c] },
            _ => channel(mode, x[c], y[c]),
        });
        let there = a + b * (1.0 - a);
        let all = b * (1.0 - mask) + there * mask;
        if all <= 1e-5 {
            return [0.0; 4];
        }
        return done(std::array::from_fn(|c| (b * x[c] * (1.0 - mask) + (a * ((1.0 - b) * y[c] + b * m[c]) + b * x[c] * (1.0 - a)) * mask) / all), all);
    }
    let a = a * mask;
    let (fa, fb) = parts(mode, a, b);
    let (pa, pb) = (a * fa, b * fb);
    let all = pa + pb;
    if all <= 1e-5 { [0.0; 4] } else { done(std::array::from_fn(|c| (pa * y[c] + pb * x[c]) / all), all) }
}

/// How much of the layer an alpha operator leaves, and how much of the base.
fn parts(mode: usize, a: f32, b: f32) -> (f32, f32) {
    match mode - OPERATORS {
        0 => (b, 0.0),
        1 => (1.0 - b, 0.0),
        2 => (b, 1.0 - a),
        3 => (1.0 - b, 1.0),
        4 => (0.0, a),
        5 => (0.0, 1.0 - a),
        6 => (1.0 - b, a),
        _ => (1.0 - b, 1.0 - a),
    }
}

/// [`composite`] of light.
fn composite_light(base: &Light, top: &Light, mask: Option<&GrayImage>, (x, y): (i64, i64), mode: usize, opacity: f32, fit: bool) -> Light {
    let (w, h) = base.size();
    let own = mask.is_some_and(|m| m.dimensions() == top.size());
    let sized = (fit && top.size() != (w, h)).then(|| light::scale(&top.img, Method::Bicubic, w, h, true));
    let mask = mask.map(|m| if own && sized.is_some() { resize_mask(m, w, h, true) } else { let t = sized.as_ref().unwrap_or(&top.img); fitted(m, t.width(), t.height()) });
    let top = sized.as_ref().unwrap_or(&top.img);
    let mut o = base.clone();
    let (tw, th) = (i64::from(top.width()), i64::from(top.height()));
    for (px, py, p) in o.img.enumerate_pixels_mut() {
        let (tx, ty) = (i64::from(px).saturating_sub(x), i64::from(py).saturating_sub(y));
        if (0..tw).contains(&tx) && (0..th).contains(&ty) {
            let at = (tx as u32, ty as u32);
            p.0 = over_light(p.0, top[at].0, opacity, mask.as_ref().map_or(1.0, |m| f32::from(m[at][0]) / 255.0), mode);
        } else if mode >= OPERATORS {
            p.0 = over_light(p.0, [0.0; 4], 1.0, 1.0, mode);
        }
    }
    o
}

/// A layer on a base at (x, y), what reaches past the base cut off. A mask of the layer's own size goes along with it, any other is fitted
/// to it; the transparency of both pictures counts. `fit`: brought to the base's size first, cut to its ratio.
fn composite(base: &RgbaImage, top: &RgbaImage, mask: Option<&GrayImage>, (x, y): (i64, i64), mode: usize, opacity: f32, fit: bool) -> RgbaImage {
    let (w, h) = base.dimensions();
    let own = mask.filter(|m| m.dimensions() == top.dimensions());
    let sized = (fit && top.dimensions() != (w, h)).then(|| ops::scale(top, Method::Bicubic, w, h, true));
    let mask = mask.map(|m| if own.is_some() && sized.is_some() { resize_mask(m, w, h, true) } else { let t = sized.as_ref().unwrap_or(top); fitted(m, t.width(), t.height()) });
    let top = sized.as_ref().unwrap_or(top);
    let mut o = base.clone();
    let (tw, th) = (i64::from(top.width()), i64::from(top.height()));
    for (px, py, p) in o.enumerate_pixels_mut() {
        let (tx, ty) = (i64::from(px).saturating_sub(x), i64::from(py).saturating_sub(y));
        if (0..tw).contains(&tx) && (0..th).contains(&ty) {
            let at = (tx as u32, ty as u32);
            *p = over(*p, top[at], opacity, mask.as_ref().map_or(1.0, |m| f32::from(m[at][0]) / 255.0), mode);
        } else if mode >= OPERATORS {
            // (around the layer there is nothing of it: an operator goes by that too)
            *p = over(*p, Rgba([0; 4]), 1.0, 1.0, mode);
        }
    }
    o
}

pub fn run(nums: &Nums, ins: &[Option<Data>]) -> Result<LocalOut, String> {
    let need = |i: usize, what: &str| imgs_at(ins, i).filter(|v| !v.is_empty()).ok_or_else(|| format!("少{what}"));
    let (base, top) = (need(0, "底图")?, need(1, "上层")?);
    let masks = masks_at(ins, 2).filter(|v| !v.is_empty());
    let n = base.len().max(top.len()).max(masks.as_ref().map_or(0, Vec::len)).max(nums.len());
    let one = |k: usize| {
        let p = nums.params(k);
        let fit = p.get("resize_source").and_then(serde_json::Value::as_bool).unwrap_or(false);
        let (mask, at, mode, opacity) = (masks.as_ref().map(|v| cyc(v, k)), (num_of(&p, "x") as i64, num_of(&p, "y") as i64), choice(&p, "blend_mode", BLENDS), num_of(&p, "opacity").clamp(0.0, 1.0) as f32);
        // (one of light makes the other light too)
        Ok(match (cyc(&base, k), cyc(&top, k)) {
            (Img::Byte(base), Img::Byte(top)) => Img::Byte(composite(base, top, mask, at, mode, opacity, fit)),
            _ if !lights(mode) => return Err(format!("HDR 图像不能用混合模式「{}」：先用「HDR 转 SDR」", BLENDS[mode])),
            (base, top) => {
                let gain = base.gain().or(top.gain()).unwrap_or(1.0);
                Img::Light(composite_light(&base.light(gain), &top.light(gain), mask, at, mode, opacity, fit))
            }
        })
    };
    out(vec![imgs_out((0..n).map(one).collect::<Result<_, _>>()?)])
}

// ---------------------------------------------------------------- Stitch Images

/// Where pictures of these sizes go in one: how large that is, and the corner and the size of each. In a row, in a column (`match`: all as
/// high, or as wide, as the first) or in a grid, whose cells (0: the first picture's size) hold each whole. What is smaller is in the middle.
#[allow(clippy::type_complexity)]
fn places(all: &[(u32, u32)], p: &Params) -> Result<((u32, u32), Vec<((u32, u32), (u32, u32))>), String> {
    let num = |k: &str| num_of(p, k).max(0.0) as u32;
    let flag = |k: &str| p.get(k).and_then(serde_json::Value::as_bool).unwrap_or(true);
    let (way, gap) = (choice(p, "layout", STITCHES), u64::from(num("spacing")));
    let first = all[0];
    let other = |a: u32, b: u32, to: u32| ((f64::from(a) * f64::from(to) / f64::from(b.max(1))).round() as u32).max(1);
    let (cw, ch) = match (num("cell_width"), num("cell_height")) {
        (0, 0) => first,
        (0, h) => (other(first.0, first.1, h), h),
        (w, 0) => (w, other(first.1, first.0, w)),
        cell => cell,
    };
    let cols = (num("columns") as usize).max(1);
    let size = |(w, h): (u32, u32)| match way {
        0 if flag("match") && h != first.1 => (other(w, h, first.1), first.1),
        1 if flag("match") && w != first.0 => (first.0, other(h, w, first.0)),
        2 => frame::inside((w, h), (cw, ch)),
        _ => (w, h),
    };
    let sizes: Vec<(u32, u32)> = all.iter().map(|x| size(*x)).collect();
    let run = |v: &mut dyn Iterator<Item = u32>| v.fold((0u64, 0u64), |(sum, n), x| (sum + u64::from(x), n + 1));
    let along = |(sum, n): (u64, u64)| sum + gap * n.saturating_sub(1);
    let (w, h) = match way {
        0 => (along(run(&mut sizes.iter().map(|s| s.0))), u64::from(sizes.iter().map(|s| s.1).max().unwrap_or(1))),
        1 => (u64::from(sizes.iter().map(|s| s.0).max().unwrap_or(1)), along(run(&mut sizes.iter().map(|s| s.1)))),
        _ => (along((u64::from(cw) * cols as u64, cols as u64)), along((u64::from(ch) * all.len().div_ceil(cols) as u64, all.len().div_ceil(cols) as u64))),
    };
    if w > u64::from(MAX_SIDE) || h > u64::from(MAX_SIDE) {
        return Err(format!("拼出来是 {w} × {h}，超过 {MAX_SIDE} 像素"));
    }
    let mut at = 0i64;
    let mut out = Vec::new();
    for (i, (pw, ph)) in sizes.into_iter().enumerate() {
        let gap = gap as i64;
        let (px, py) = match way {
            0 => (at, (h as i64 - i64::from(ph)) / 2),
            1 => ((w as i64 - i64::from(pw)) / 2, at),
            _ => ((i % cols) as i64 * (i64::from(cw) + gap) + i64::from((cw - pw) / 2), (i / cols) as i64 * (i64::from(ch) + gap) + i64::from((ch - ph) / 2)),
        };
        at += i64::from(if way == 0 { pw } else { ph }) + gap;
        out.push(((px as u32, py as u32), (pw, ph)));
    }
    Ok(((w as u32, h as u32), out))
}

/// Pictures in one ([`places`]), on a ground of a colour, which shows through their clear parts.
fn stitch(all: &[&RgbaImage], p: &Params) -> Result<RgbaImage, String> {
    let ((w, h), places) = places(&all.iter().map(|x| x.dimensions()).collect::<Vec<_>>(), p)?;
    let lanczos = |x: &RgbaImage, (w, h): (u32, u32)| if x.dimensions() == (w, h) { x.clone() } else { ops::scale(x, Method::Lanczos, w, h, false) };
    let mut o = RgbaImage::from_pixel(w, h, Rgba(fill_of(&str_of(p, "color"))?));
    for (x, ((px, py), size)) in all.iter().zip(places) {
        for (dx, dy, q) in lanczos(x, size).enumerate_pixels() {
            let to = o.get_pixel_mut(px + dx, py + dy);
            *to = over(*to, *q, 1.0, 1.0, 0);
        }
    }
    Ok(o)
}

/// The same where one of them is of light: all of it is.
fn stitch_light(all: &[&Img], p: &Params) -> Result<Light, String> {
    let ((w, h), places) = places(&all.iter().map(|x| x.size()).collect::<Vec<_>>(), p)?;
    let gain = all.iter().find_map(|x| x.gain()).unwrap_or(1.0);
    let mut o = image::Rgba32FImage::from_pixel(w, h, light::fill(fill_of(&str_of(p, "color"))?));
    for (x, ((px, py), (pw, ph))) in all.iter().zip(places) {
        for (dx, dy, q) in light::scale(&x.light(gain).img, Method::Lanczos, pw, ph, false).enumerate_pixels() {
            let to = o.get_pixel_mut(px + dx, py + dy);
            to.0 = over_light(to.0, q.0, 1.0, 1.0, 0);
        }
    }
    Ok(Light { img: o, gain })
}

/// Stitch Images: every picture of every wire in one, wire by wire; or one of each wire at a time, the shorter lists going round.
pub fn stitch_all(nums: &Nums, ins: &[Option<Data>], wires: usize) -> Result<LocalOut, String> {
    // (each wire's pictures and, behind all of them, its masks)
    let mut lists: Vec<Vec<(Img, Option<GrayImage>)>> = Vec::new();
    let mut masked = false;
    for i in 0..wires {
        let Some(imgs) = imgs_at(ins, i).filter(|v| !v.is_empty()) else { continue };
        let masks = masks_at(ins, wires + i).filter(|v| !v.is_empty());
        masked |= masks.is_some();
        let one = |k: usize| {
            let img = cyc(&imgs, k).clone();
            let mask = masks.as_ref().map(|m| matching(cyc(m, k), img.size())).transpose()?;
            Ok((img, mask))
        };
        lists.push((0..imgs.len().max(masks.as_ref().map_or(0, Vec::len))).map(one).collect::<Result<_, String>>()?);
    }
    let most = lists.iter().map(Vec::len).max().ok_or("少图")?;
    let whole = nums.params(0).get("whole").and_then(serde_json::Value::as_bool).unwrap_or(true);
    let n = if whole { nums.len().max(1) } else { most.max(nums.len()) };
    let these = |k: usize| -> Vec<&(Img, Option<GrayImage>)> { if whole { lists.iter().flatten().collect() } else { lists.iter().map(|v| cyc(v, k)).collect() } };
    let one = |k: usize| {
        let all: Vec<&Img> = these(k).iter().map(|x| &x.0).collect();
        let bytes: Option<Vec<&RgbaImage>> = all.iter().map(|x| if let Img::Byte(i) = x { Some(i) } else { None }).collect();
        match bytes {
            Some(all) => stitch(&all, &nums.params(k)).map(Img::Byte),
            None => stitch_light(&all, &nums.params(k)).map(Img::Light),
        }
    };
    let made = (0..n).map(one).collect::<Result<_, _>>()?;
    if !masked {
        return out(vec![imgs_out(made)]);
    }
    // (the masks at the pictures' places, black where there is none and between them)
    let mask = |k: usize| {
        let mut p = nums.params(k);
        p.insert("color".to_owned(), "#000000".into());
        let grey: Vec<RgbaImage> = these(k).iter().map(|(img, m)| m.as_ref().map_or_else(|| { let (w, h) = img.size(); RgbaImage::from_pixel(w, h, Rgba([0, 0, 0, 255])) }, ops::mask_to_image)).collect();
        stitch(&grey.iter().collect::<Vec<_>>(), &p).map(|o| red(&o))
    };
    out(vec![imgs_out(made), mask_out((0..n).map(mask).collect::<Result<_, _>>()?)])
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;
    use serde_json::{Value, json};

    fn px(c: [u8; 4]) -> RgbaImage {
        RgbaImage::from_pixel(1, 1, Rgba(c))
    }

    fn mode(name: &str) -> usize {
        BLENDS.iter().position(|m| *m == name).unwrap()
    }

    #[test]
    fn the_blend_modes_are_photoshops() {
        assert_eq!((mode("明度") + 1, mode("SRC_IN")), (OPERATORS, OPERATORS));
        // (a base of 51 / 128 / 204, a layer of 102 / 128 / 255)
        let over = |name: &str, opacity: f32| composite(&px([51, 128, 204, 255]), &px([102, 128, 255, 255]), None, (0, 0), mode(name), opacity, false)[(0, 0)].0;
        for (name, is) in [
            ("正常", [102, 128, 255]),
            ("变暗", [51, 128, 204]),
            ("正片叠底", [20, 64, 204]),
            ("颜色加深", [0, 2, 204]),
            ("线性加深", [0, 1, 204]),
            ("变亮", [102, 128, 255]),
            ("滤色", [133, 192, 255]),
            ("颜色减淡", [85, 255, 255]),
            ("线性减淡（添加）", [153, 255, 255]),
            ("叠加", [41, 128, 255]),
            ("柔光", [43, 128, 228]),
            ("强光", [41, 128, 255]),
            ("线性光", [0, 129, 255]),
            ("差值", [51, 0, 51]),
            ("排除", [112, 127, 51]),
            ("减去", [0, 0, 0]),
            ("划分", [128, 255, 204]),
        ] {
            assert_eq!(over(name, 1.0)[..3], is, "{name}");
            assert_eq!(over(name, 0.0), [51, 128, 204, 255], "{name}: not there");
        }
        // (half of what is added, half of what is taken away)
        assert_eq!((over("线性减淡（添加）", 0.5)[0], over("减去", 0.5)[2]), (102, 77));
        // (hue and colour keep the base's lightness, luminosity takes the layer's; a grey layer has no colour)
        let of = |name: &str, top: [u8; 4]| composite(&px([200, 40, 40, 255]), &px(top), None, (0, 0), mode(name), 1.0, false)[(0, 0)].0;
        let light = |c: [u8; 4]| 0.3 * f32::from(c[0]) + 0.59 * f32::from(c[1]) + 0.11 * f32::from(c[2]);
        for name in ["色相", "颜色", "饱和度"] {
            assert!((light(of(name, [30, 60, 220, 255])) - light([200, 40, 40, 255])).abs() < 1.5, "{name}");
        }
        assert!((light(of("明度", [30, 60, 220, 255])) - light([30, 60, 220, 255])).abs() < 1.5);
        let grey = of("颜色", [90, 90, 90, 255]);
        assert!(grey[0] == grey[1] && grey[1] == grey[2]);
        assert!(of("色相", [30, 60, 220, 255])[2] > of("色相", [30, 60, 220, 255])[0], "blue now");
    }

    /// The transparency of both counts, in the colour and in what comes out.
    #[test]
    fn clear_parts_are_clear() {
        let (red, blue) = ([255, 0, 0, 255], [0, 0, 255, 255]);
        let over = |b: [u8; 4], t: [u8; 4], m: usize| composite(&px(b), &px(t), None, (0, 0), m, 1.0, false)[(0, 0)].0;
        assert_eq!(over(blue, [255, 0, 0, 0], 0), blue, "a clear layer shows the base");
        assert_eq!(over(blue, [255, 0, 0, 128], 0), [128, 0, 127, 255]);
        assert_eq!(over([9, 9, 9, 0], [255, 0, 0, 128], 0), [255, 0, 0, 128], "over nothing: itself, its colour whole");
        assert_eq!(over([0, 0, 255, 128], [255, 0, 0, 128], 0), [170, 0, 85, 192]);
        assert_eq!(over([0, 0, 255, 128], [255, 255, 0, 255], mode("正片叠底")), [127, 127, 0, 255], "multiplied where there is a base, itself where not");
        for (name, both, base_alone, top_alone) in [
            ("SRC_IN", red, [0; 4], [0; 4]),
            ("SRC_OUT", [0; 4], [0; 4], red),
            ("SRC_ATOP", red, blue, [0; 4]),
            ("DST_OVER", blue, blue, red),
            ("DST_IN", blue, [0; 4], [0; 4]),
            ("DST_OUT", [0; 4], blue, [0; 4]),
            ("DST_ATOP", blue, [0; 4], red),
            ("XOR", [0; 4], blue, red),
        ] {
            let m = mode(name);
            assert_eq!((over(blue, red, m), over(blue, [0; 4], m), over([0; 4], red, m)), (both, base_alone, top_alone), "{name}");
            // (around a layer smaller than the base there is none of it)
            let o = composite(&RgbaImage::from_pixel(3, 1, Rgba(blue)), &px(red), None, (1, 0), m, 1.0, false);
            assert_eq!((o[(0, 0)].0, o[(1, 0)].0, o[(2, 0)].0), (base_alone, both, base_alone), "{name}");
        }
    }

    #[test]
    fn a_layer_is_placed_masked_and_fitted() {
        let base = RgbaImage::from_pixel(8, 6, Rgba([0, 0, 255, 255]));
        let top = RgbaImage::from_fn(4, 4, |x, y| Rgba([x as u8 * 60, y as u8 * 60, 0, 255]));
        let at = |x: i64, y: i64| composite(&base, &top, None, (x, y), 0, 1.0, false);
        let o = at(2, 1);
        assert_eq!((o[(2, 1)], o[(5, 4)], o[(1, 1)], o[(6, 1)]), (top[(0, 0)], top[(3, 3)], base[(1, 1)], base[(6, 1)]));
        assert_eq!((at(-2, -1)[(0, 0)], at(6, 4)[(7, 5)]), (top[(2, 1)], top[(1, 1)]), "what reaches out is cut off");
        assert_eq!((at(100, -100), at(i64::MIN, i64::MAX)), (base.clone(), base.clone()));
        let white = |w: u32, h: u32, f: &dyn Fn(u32) -> bool| GrayImage::from_fn(w, h, |x, _| Luma([if f(x) { 255 } else { 0 }]));
        let o = composite(&base, &top, Some(&white(4, 4, &|x| x > 1)), (0, 0), 0, 1.0, false);
        assert_eq!((o[(1, 0)], o[(2, 0)]), (base[(1, 0)], top[(2, 0)]), "white shows the layer");
        assert_eq!(composite(&base, &top, Some(&white(9, 9, &|_| true)), (0, 0), 0, 1.0, false), at(0, 0), "a mask of another size is fitted");
        // (scaled to the base: all of it covered, a mask of the layer's own size with it)
        let wide = RgbaImage::from_fn(16, 6, |x, _| if (4..12).contains(&x) { Rgba([255, 0, 0, 255]) } else { Rgba([0, 255, 0, 255]) });
        assert!(composite(&base, &wide, None, (0, 0), 0, 1.0, true).pixels().all(|p| p.0 == [255, 0, 0, 255]), "cut to the base's ratio");
        assert!(composite(&base, &wide, Some(&white(16, 6, &|x| (4..12).contains(&x))), (0, 0), 0, 1.0, true).pixels().all(|p| p.0 == [255, 0, 0, 255]));
    }

    #[test]
    fn pictures_in_a_row_a_column_or_a_grid() {
        let pic = |w: u32, h: u32, c: u8| RgbaImage::from_pixel(w, h, Rgba([c, c, c, 255]));
        let all = [pic(8, 4, 10), pic(4, 4, 20), pic(2, 8, 30)];
        let run = |v: &[(&str, Value)]| {
            let p: Params = [("match", json!(true)), ("color", json!("#ffffff")), ("columns", json!(2))].iter().chain(v).map(|(k, v)| ((*k).to_owned(), v.clone())).collect();
            stitch(&all.iter().collect::<Vec<_>>(), &p)
        };
        let row = run(&[("layout", json!("横向")), ("spacing", json!(2))]).unwrap();
        assert_eq!((row.dimensions(), row[(0, 0)][0], row[(8, 0)][0], row[(10, 0)][0], row[(16, 3)][0]), ((8 + 2 + 4 + 2 + 1, 4), 10, 255, 20, 30), "all as high as the first");
        let row = run(&[("layout", json!("横向")), ("match", json!(false))]).unwrap();
        assert_eq!((row.dimensions(), row[(0, 1)][0], row[(0, 2)][0], row[(12, 0)][0]), ((14, 8), 255, 10, 30), "in the middle, the ground around");
        assert_eq!(run(&[("layout", json!("纵向"))]).unwrap().dimensions(), (8, 4 + 8 + 32));
        // (a grid: the first's size a cell, or one side told; each whole in it)
        let grid = run(&[("layout", json!("网格")), ("spacing", json!(1))]).unwrap();
        assert_eq!((grid.dimensions(), grid[(9, 0)][0], grid[(11, 0)][0], grid[(3, 5)][0], grid[(0, 5)][0], grid[(10, 6)][0]), ((17, 9), 255, 20, 30, 255, 255));
        assert_eq!(grid.pixels().filter(|p| p[0] == 30).count(), 4, "2 × 8 in 8 × 4 is 1 × 4");
        assert_eq!(run(&[("layout", json!("网格")), ("cell_width", json!(16)), ("columns", json!(3))]).unwrap().dimensions(), (48, 8));
        assert!(run(&[("layout", json!("网格")), ("cell_width", json!(16000))]).unwrap_err().contains("32000"));
        // (the ground shows through what is clear; no colour: it stays clear)
        let clear = [RgbaImage::from_pixel(2, 2, Rgba([255, 0, 0, 0])), pic(2, 2, 7)];
        let on = |color: &str| stitch(&clear.iter().collect::<Vec<_>>(), &[("color".to_owned(), json!(color))].into_iter().collect()).unwrap();
        assert_eq!((on("#00ff00")[(0, 0)].0, on("")[(0, 0)].0, on("")[(2, 0)].0), ([0, 255, 0, 255], [0; 4], [7, 7, 7, 255]));
    }
}
