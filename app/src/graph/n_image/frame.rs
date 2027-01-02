//! What changes a picture's frame: Resize, Crop, Rotate & Flip, Expand Canvas; and Image Size, which tells it. In the picture's place of the
//! first three a mask or a video may be as well, and a mask goes along with any of them. What happens is worked out from the size alone
//! ([`Change`]), so a picture, its mask and a video of it come out alike.

use std::path::{Path, PathBuf};
use std::process::Stdio;

use image::{GrayImage, ImageBuffer, Luma, Pixel, Rgba, RgbaImage, imageops};

use super::super::local::{Dirs, LocalOut, Nums, cyc, fitted, imgs_at, imgs_out, mask_out, masks_at, num_of, str_of, via_rgba};
use super::super::n_media::{need_ffmpeg, transcode};
use super::super::{Data, Do, Params};
use super::{Mt, choice, fill_of, out};
use crate::light::{self, Img, Light};
use crate::ops::{self, MAX_SIDE, Method};

/// Resize: what the size is told by, and what becomes of another ratio.
pub const SIZES: &[&str] = &["宽高", "倍数", "最长边", "最短边", "总像素"];
pub const FITS: &[&str] = &["拉伸", "裁剪", "填充"];
/// Crop: where.
pub const PLACES: &[&str] = &["坐标", "居中", "随机", "遮罩范围"];
/// Rotate & Flip: the turns (clockwise), then the flips.
pub const TURNS: &[&str] = &["不旋转", "顺时针 90°", "180°", "逆时针 90°"];
pub const FLIPS: &[&str] = &["不翻转", "水平", "垂直"];
/// Expand Canvas: what the new size is told by, and what is in the new part.
pub const GROWS: &[&str] = &["像素", "倍数", "取整到倍数"];
pub const FILLS: &[&str] = &["颜色", "镜像", "边缘延伸"];

/// What is done to a frame, of one size.
#[derive(Clone, Debug, PartialEq)]
enum Change {
    /// To another size; `crop`: cut to its ratio first, about the middle.
    Scale { to: (u32, u32), crop: bool, method: Method },
    /// To the size `inner`, in the middle of a frame of `to`.
    Pad { to: (u32, u32), inner: (u32, u32), method: Method },
    Cut { at: (u32, u32), size: (u32, u32) },
    /// Turned (`TURNS`), then flipped (`FLIPS`).
    Turn { turn: usize, flip: usize },
}

impl Change {
    fn picture(&self, x: &RgbaImage, fill: [u8; 4]) -> RgbaImage {
        match *self {
            Change::Scale { to, crop, method } => ops::scale(x, method, to.0, to.1, crop),
            Change::Pad { to, inner, method } => {
                let mut o = RgbaImage::from_pixel(to.0, to.1, Rgba(fill));
                imageops::replace(&mut o, &ops::scale(x, method, inner.0, inner.1, false), i64::from((to.0 - inner.0) / 2), i64::from((to.1 - inner.1) / 2));
                o
            }
            Change::Cut { at, size } => imageops::crop_imm(x, at.0, at.1, size.0, size.1).to_image(),
            Change::Turn { turn, flip } => turned(x, turn, flip),
        }
    }

    /// The same of a picture of light.
    fn light(&self, l: &Light, fill: [u8; 4]) -> Light {
        let x = &l.img;
        let img = match *self {
            Change::Scale { to, crop, method } => light::scale(x, method, to.0, to.1, crop),
            Change::Pad { to, inner, method } => {
                let mut o = image::Rgba32FImage::from_pixel(to.0, to.1, light::fill(fill));
                imageops::replace(&mut o, &light::scale(x, method, inner.0, inner.1, false), i64::from((to.0 - inner.0) / 2), i64::from((to.1 - inner.1) / 2));
                o
            }
            Change::Cut { at, size } => imageops::crop_imm(x, at.0, at.1, size.0, size.1).to_image(),
            Change::Turn { turn, flip } => turned(x, turn, flip),
        };
        Light { img, gain: l.gain }
    }

    /// The same of a mask (nearest keeps it hard, the others soften it as they do a picture); what is added is not masked.
    fn mask(&self, x: &GrayImage) -> GrayImage {
        match *self {
            Change::Cut { at, size } => imageops::crop_imm(x, at.0, at.1, size.0, size.1).to_image(),
            Change::Turn { turn, flip } => turned(x, turn, flip),
            _ => via_rgba(x, |x| self.picture(x, [0, 0, 0, 255])),
        }
    }

    /// What a frame of `from` is afterwards.
    fn size(&self, from: (u32, u32)) -> (u32, u32) {
        match *self {
            Change::Scale { to, .. } | Change::Pad { to, .. } => to,
            Change::Cut { size, .. } => size,
            Change::Turn { turn, .. } => if turn % 2 == 1 { (from.1, from.0) } else { from },
        }
    }

    /// The same as ffmpeg's filters, for a video of `from` (`None`: nothing changes).
    fn filter(&self, from: (u32, u32), fill: [u8; 4]) -> Option<String> {
        // (a scaler keeps the shape a picture shows in by pixels that are no squares any more: `setsar` makes it what was asked for)
        let scale = |(w, h): (u32, u32), m: Method| format!("scale={w}:{h}:flags={}", flag(m));
        let steps: Vec<String> = match *self {
            Change::Scale { to, crop, method } => {
                let (x, y, w, h) = if crop { ops::centre_cut(from, to) } else { (0, 0, from.0, from.1) };
                let cut = ((w, h) != from).then(|| format!("crop={w}:{h}:{x}:{y}"));
                cut.into_iter().chain((to != from).then(|| format!("{},setsar=1", scale(to, method)))).collect()
            }
            Change::Pad { to, inner, method } => {
                let ground = format!("pad={}:{}:{}:{}:color=0x{:02x}{:02x}{:02x}", to.0, to.1, (to.0 - inner.0) / 2, (to.1 - inner.1) / 2, fill[0], fill[1], fill[2]);
                (inner != from).then(|| format!("{},setsar=1", scale(inner, method))).into_iter().chain((to != inner).then_some(ground)).collect()
            }
            Change::Cut { at, size } => (size != from).then(|| format!("crop={}:{}:{}:{}", size.0, size.1, at.0, at.1)).into_iter().collect(),
            Change::Turn { turn, flip } => {
                let turn = ["", "transpose=clock", "hflip,vflip", "transpose=cclock"][turn];
                let flip = ["", "hflip", "vflip"][flip];
                let done = [turn, flip].into_iter().filter(|s| !s.is_empty()).map(str::to_owned).collect::<Vec<_>>();
                // (the encoder takes even sizes)
                let (w, h) = self.size(from);
                let even = (!done.is_empty() && (w % 2 == 1 || h % 2 == 1)).then(|| format!("crop={}:{}:0:0", (w & !1).max(2), (h & !1).max(2)));
                done.into_iter().chain(even).collect()
            }
        };
        (!steps.is_empty()).then(|| steps.join(","))
    }
}

/// ffmpeg's name of a method.
fn flag(m: Method) -> &'static str {
    match m {
        Method::Nearest => "neighbor",
        Method::Bilinear => "bilinear",
        Method::Area => "area",
        Method::Bicubic => "bicubic",
        Method::Lanczos => "lanczos",
    }
}

fn turned<P: Pixel + 'static>(x: &ImageBuffer<P, Vec<P::Subpixel>>, turn: usize, flip: usize) -> ImageBuffer<P, Vec<P::Subpixel>> {
    let t = match turn {
        1 => imageops::rotate90(x),
        2 => imageops::rotate180(x),
        3 => imageops::rotate270(x),
        _ => x.clone(),
    };
    match flip {
        1 => imageops::flip_horizontal(&t),
        2 => imageops::flip_vertical(&t),
        _ => t,
    }
}

/// How big a picture is that keeps its ratio inside `to` and touches two of its sides.
pub(super) fn inside((w, h): (u32, u32), to: (u32, u32)) -> (u32, u32) {
    let s = (f64::from(to.0) / f64::from(w.max(1))).min(f64::from(to.1) / f64::from(h.max(1)));
    // (what divides evenly may come out a hair less)
    let side = |v: u32, most: u32| ((f64::from(v) * s + 1e-6) as u32).clamp(1, most);
    (side(w, to.0), side(h, to.1))
}

/// A side as a whole number of steps (1: any), at least one, and no more than there may be unless it was more.
fn stepped(v: f64, step: u32) -> u32 {
    let near = (v / f64::from(step)).round_ties_even().max(1.0) as u32;
    let side = near.saturating_mul(step);
    if side > MAX_SIDE && v <= f64::from(MAX_SIDE) { MAX_SIDE / step * step } else { side }
}

/// Resize. The sides are multiples of what it says, and of `least` (2 for a video).
fn resize(p: &Params, (w, h): (u32, u32), least: u32) -> Result<Change, String> {
    let num = |k: &str| num_of(p, k);
    let method = ops::method(&str_of(p, "method"));
    let multiple = num("multiple").clamp(1.0, 4096.0) as u32;
    let step = if multiple % least == 0 { multiple } else { multiple * least };
    let (fw, fh) = (f64::from(w), f64::from(h));
    let by = |f: f64| (stepped(fw * f, step), stepped(fh * f, step));
    let way = choice(p, "mode", SIZES);
    let to = match way {
        1 => by(f64::from(num("factor") as f32)),
        2 | 3 => {
            let side = if way == 2 { w.max(h) } else { w.min(h) };
            by(f64::from(num("side").max(1.0) as f32 / side.max(1) as f32))
        }
        // (a million pixels is 1024 × 1024, as in ComfyUI)
        4 => by(((f64::from(num("megapixels") as f32) * 1024.0 * 1024.0).floor().max(0.0) / (fw * fh).max(1.0)).sqrt()),
        _ => match (num("width").max(0.0), num("height").max(0.0)) {
            (0.0, 0.0) => by(1.0),
            (0.0, y) => (stepped(fw * y / fh.max(1.0), step), stepped(y, step)),
            (x, 0.0) => (stepped(x, step), stepped(fh * x / fw.max(1.0), step)),
            (x, y) => (stepped(x, step), stepped(y, step)),
        },
    };
    if to.0 > MAX_SIDE || to.1 > MAX_SIDE {
        return Err(format!("缩放后是 {} × {}，超过 {MAX_SIDE} 像素", to.0, to.1));
    }
    // (told by one number, the ratio is the picture's own: rounding to a multiple bends it by a hair)
    Ok(match if way == 0 { choice(p, "fit", FITS) } else { 0 } {
        2 => {
            let (a, b) = inside((w, h), to);
            Change::Pad { to, inner: ((a / least * least).max(least), (b / least * least).max(least)), method }
        }
        fit => Change::Scale { to, crop: fit == 1, method },
    })
}

/// Crop: the part of a picture, its corner and its sides multiples of `step`. `mask`: what goes along, which the mask's range goes by (with
/// none, where the picture shows).
fn cut(p: &Params, (w, h): (u32, u32), mask: Option<&GrayImage>, step: u32) -> Result<Change, String> {
    let num = |k: &str| num_of(p, k).max(0.0) as u32;
    let (want_w, want_h) = (num("width"), num("height"));
    let part = |want: u32, all: u32| if want == 0 { all } else { want.min(all) };
    let (x, y, cw, ch) = match choice(p, "mode", PLACES) {
        0 => {
            let (x, y) = (num("x").min(w.saturating_sub(1)), num("y").min(h.saturating_sub(1)));
            (x, y, part(want_w, w - x), part(want_h, h - y))
        }
        1 => {
            let (cw, ch) = (part(want_w, w), part(want_h, h));
            ((w - cw) / 2, (h - ch) / 2, cw, ch)
        }
        2 => {
            // (seeded anew for each picture: the same size gets the same place, as ComfyUI's)
            let mut rng = Mt::new(num_of(p, "seed").max(0.0) as u64);
            let (cw, ch) = (part(want_w, w), part(want_h, h));
            let mut place = |room: u32| if room > 0 { rng.randint(room + 1) } else { 0 };
            let x = place(w - cw);
            (x, place(h - ch), cw, ch)
        }
        _ => {
            let [x, y, cw, ch] = bounds(mask.ok_or("按遮罩范围裁剪要接遮罩")?, num("padding"));
            (x, y, cw, ch)
        }
    };
    if step == 1 {
        return Ok(Change::Cut { at: (x, y), size: (cw, ch) });
    }
    // (a video's: even, and no less than what was asked for)
    let even = |at: u32, len: u32, all: u32| {
        let from = at & !1;
        (from, (at + len - from).div_ceil(2).saturating_mul(2).min((all - from) & !1).max(2))
    };
    let ((x, cw), (y, ch)) = (even(x, cw, w), even(y, ch, h));
    Ok(Change::Cut { at: (x, y), size: (cw, ch) })
}

/// The box around what a mask covers, `pad` pixels wider on each side (within the mask): x, y, width, height. An empty mask: all of it.
fn bounds(m: &GrayImage, pad: u32) -> [u32; 4] {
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

/// Where a picture shows, as a mask; none for one that shows everywhere.
fn seen(img: &Img) -> Option<GrayImage> {
    let (w, h) = img.size();
    match img {
        Img::Byte(i) => i.pixels().any(|p| p[3] < 255).then(|| GrayImage::from_fn(w, h, |x, y| Luma([i[(x, y)][3]]))),
        Img::Light(l) => (!l.opaque()).then(|| GrayImage::from_fn(w, h, |x, y| Luma([(l.img[(x, y)][3] * 255.0).ceil() as u8]))),
    }
}

fn change(op: Do, p: &Params, size: (u32, u32), mask: Option<&GrayImage>, step: u32) -> Result<Change, String> {
    match op {
        Do::Resize => resize(p, size, step),
        Do::ImageCrop => cut(p, size, mask, step),
        _ => Ok(Change::Turn { turn: choice(p, "rotate", TURNS), flip: choice(p, "flip", FLIPS) }),
    }
}

/// The colour around a picture that keeps its ratio.
fn ground(p: &Params, c: &Change) -> Result<[u8; 4], String> {
    if matches!(c, Change::Pad { .. }) { fill_of(&str_of(p, "color")) } else { Ok([0; 4]) }
}

/// Resize, Crop and Rotate & Flip, item by item; the shorter of the lists goes round.
pub fn run(op: Do, nums: &Nums, ins: &[Option<Data>], dirs: &Dirs) -> Result<LocalOut, String> {
    let masks = masks_at(ins, 1).filter(|v| !v.is_empty());
    let with = masks.as_ref().map_or(0, Vec::len);
    let mut cuts = Vec::new();
    let (main, along) = match ins.first() {
        Some(Some(Data::Video(v))) if !v.is_empty() => videos(op, nums, v, masks.as_deref().unwrap_or(&[]), dirs, &mut cuts)?,
        Some(Some(Data::Mask(_))) => {
            let all = masks_at(ins, 0).filter(|v| !v.is_empty()).ok_or("少遮罩")?;
            let (mut made, mut along) = (Vec::new(), Vec::new());
            for k in 0..all.len().max(nums.len()).max(with) {
                let (p, m) = (nums.params(k), cyc(&all, k));
                let other = masks.as_ref().map(|v| fitted(cyc(v, k), m.width(), m.height()));
                let c = change(op, &p, m.dimensions(), Some(other.as_ref().unwrap_or(m)), 1)?;
                made.push(c.mask(m));
                along.extend(other.map(|o| c.mask(&o)));
                cuts.push(c);
            }
            (mask_out(made), if along.is_empty() { None } else { mask_out(along) })
        }
        _ => {
            let all = imgs_at(ins, 0).filter(|v| !v.is_empty()).ok_or("少一张图")?;
            let (mut made, mut along) = (Vec::new(), Vec::new());
            for k in 0..all.len().max(nums.len()).max(with) {
                let (p, img) = (nums.params(k), cyc(&all, k));
                let size = img.size();
                let mask = masks.as_ref().map(|v| fitted(cyc(v, k), size.0, size.1));
                let own = (op == Do::ImageCrop && mask.is_none()).then(|| seen(img)).flatten();
                let c = change(op, &p, size, mask.as_ref().or(own.as_ref()), 1)?;
                let fill = ground(&p, &c)?;
                made.push(match img {
                    Img::Byte(i) => Img::Byte(c.picture(i, fill)),
                    Img::Light(l) => Img::Light(c.light(l, fill)),
                });
                // (no mask in: an empty one, for what was wired to it before the mask was taken off)
                along.push(mask.map_or_else(|| { let (w, h) = c.size(size); GrayImage::new(w, h) }, |m| c.mask(&m)));
                cuts.push(c);
            }
            (imgs_out(made), mask_out(along))
        }
    };
    let mut outs = vec![main, along];
    if op == Do::ImageCrop {
        let at = |f: &dyn Fn(&(u32, u32)) -> u32| Some(Data::Number(cuts.iter().filter_map(|c| if let Change::Cut { at, .. } = c { Some(f64::from(f(at))) } else { None }).collect()));
        outs.extend([at(&|a| a.0), at(&|a| a.1)]);
    }
    out(outs)
}

/// The same of videos, written again with their sound (what does not change is handed on as it is). Of the masks that go along with one
/// video each may be a frame's: Crop goes by what all of them cover, so that it stands still.
fn videos(op: Do, nums: &Nums, v: &[(PathBuf, u64)], masks: &[GrayImage], dirs: &Dirs, cuts: &mut Vec<Change>) -> Result<(Option<Data>, Option<Data>), String> {
    let bin = need_ffmpeg()?;
    let sizes = v.iter().map(|(path, _)| video_info(&bin, path, false).map(|i| i.0)).collect::<Result<Vec<_>, _>>()?;
    let mut made = Vec::new();
    for k in 0..v.len().max(nums.len()) {
        let (p, size) = (nums.params(k), *cyc(&sizes, k));
        let own: &[GrayImage] = if v.len() == 1 || masks.is_empty() { masks } else { std::slice::from_ref(cyc(masks, k)) };
        let c = change(op, &p, size, covered(own, size).as_ref(), 2)?;
        made.push(match c.filter(size, ground(&p, &c)?) {
            Some(f) => transcode(&bin, &[cyc(v, k).0.clone()], &["-vf".into(), f], &[], "mp4", dirs)?,
            None => cyc(v, k).clone(),
        });
        cuts.push(c);
    }
    let along = if masks.is_empty() { None } else { mask_out((0..masks.len().max(cuts.len())).map(|k| cyc(cuts, k).mask(&fitted(cyc(masks, k), cyc(&sizes, k).0, cyc(&sizes, k).1))).collect()) };
    Ok((Some(Data::Video(made)), along))
}

/// What any of some masks covers, in a frame of `size`.
fn covered(masks: &[GrayImage], (w, h): (u32, u32)) -> Option<GrayImage> {
    let mut all = masks.iter().map(|m| fitted(m, w, h));
    let first = all.next()?;
    Some(all.fold(first, |mut a, m| {
        a.iter_mut().zip(m.iter()).for_each(|(a, b)| *a = (*a).max(*b));
        a
    }))
}

// ---------------------------------------------------------------- Expand Canvas

/// Expand Canvas: the pictures with more around them, and masks that are white there.
pub fn expand(nums: &Nums, ins: &[Option<Data>]) -> Result<LocalOut, String> {
    let all = imgs_at(ins, 0).filter(|v| !v.is_empty()).ok_or("少一张图")?;
    let masks = masks_at(ins, 1).filter(|v| !v.is_empty());
    let (mut made, mut along) = (Vec::new(), Vec::new());
    for k in 0..all.len().max(nums.len()).max(masks.as_ref().map_or(0, Vec::len)) {
        let (p, img) = (nums.params(k), cyc(&all, k));
        let (w, h) = img.size();
        let sides = sides(&p, (w, h))?;
        let mut m = edge_mask((w, h), sides, num_of(&p, "feather").max(0.0) as u32);
        if let Some(own) = masks.as_ref().map(|v| fitted(cyc(v, k), w, h)) {
            for (x, y, v) in own.enumerate_pixels() {
                let q = m.get_pixel_mut(x + sides[0], y + sides[1]);
                q[0] = q[0].max(v[0]);
            }
        }
        made.push(match img {
            Img::Byte(i) => Img::Byte(expanded(i, sides, &p, Rgba)?),
            Img::Light(l) => Img::Light(Light { img: expanded(&l.img, sides, &p, light::fill)?, gain: l.gain }),
        });
        along.push(m);
    }
    out(vec![imgs_out(made), mask_out(along)])
}

/// How much is added: left, top, right, bottom.
fn sides(p: &Params, (w, h): (u32, u32)) -> Result<[u32; 4], String> {
    let num = |k: &str| num_of(p, k).max(0.0);
    let split = |t: u32| (t / 2, t - t / 2);
    let [l, t, r, b] = match choice(p, "mode", GROWS) {
        0 => ["left", "top", "right", "bottom"].map(|k| num(k) as u32),
        way => {
            let more = |side: u32| match way {
                1 => ((f64::from(side) * num("factor").max(1.0)).round_ties_even() as u32).saturating_sub(side),
                _ => side.next_multiple_of((num("multiple") as u32).max(1)) - side,
            };
            let ((l, r), (t, b)) = (split(more(w)), split(more(h)));
            [l, t, r, b]
        }
    };
    let (nw, nh) = (u64::from(w) + u64::from(l) + u64::from(r), u64::from(h) + u64::from(t) + u64::from(b));
    if nw > u64::from(MAX_SIDE) || nh > u64::from(MAX_SIDE) {
        return Err(format!("扩展后是 {nw} × {nh}，超过 {MAX_SIDE} 像素"));
    }
    Ok([l, t, r, b])
}

/// `ground`: a colour as a pixel of such a picture.
fn expanded<P: Pixel + 'static>(img: &ImageBuffer<P, Vec<P::Subpixel>>, [l, t, r, b]: [u32; 4], p: &Params, ground: impl Fn([u8; 4]) -> P) -> Result<ImageBuffer<P, Vec<P::Subpixel>>, String> {
    let (w, h) = img.dimensions();
    let (nw, nh) = (w + l + r, h + t + b);
    let mirror = |i: i64, n: i64| {
        let period = (2 * (n - 1)).max(1);
        let m = i.rem_euclid(period);
        (if m < n { m } else { period - m }) as u32
    };
    let last = |i: i64, n: i64| i.clamp(0, n - 1) as u32;
    let from = |edge: &dyn Fn(i64, i64) -> u32| {
        let (cols, rows): (Vec<u32>, Vec<u32>) = ((0..nw).map(|x| edge(i64::from(x) - i64::from(l), i64::from(w))).collect(), (0..nh).map(|y| edge(i64::from(y) - i64::from(t), i64::from(h))).collect());
        ImageBuffer::from_fn(nw, nh, |x, y| img[(cols[x as usize], rows[y as usize])])
    };
    Ok(match choice(p, "fill", FILLS) {
        1 => from(&mirror),
        2 => from(&last),
        _ => {
            let mut o = ImageBuffer::from_pixel(nw, nh, ground(fill_of(&str_of(p, "color"))?));
            imageops::replace(&mut o, img, i64::from(l), i64::from(t));
            o
        }
    })
}

/// The mask of what was added, reaching `feather` pixels into the picture where it was widened: as ComfyUI's Pad Image for Outpainting
/// (the nearest widened side counts, by the square of how near), but there a feather wider than half the picture did nothing.
fn edge_mask((w, h): (u32, u32), [l, t, r, b]: [u32; 4], feather: u32) -> GrayImage {
    let mut m = GrayImage::from_pixel(w + l + r, h + t + b, Luma([255]));
    for y in 0..h {
        for x in 0..w {
            let d = [(t, y), (b, h - y), (l, x), (r, w - x)].iter().filter(|s| s.0 > 0).map(|s| s.1).min();
            let v = match d {
                Some(d) if d < feather => ((feather - d) as f32 / feather as f32).powi(2),
                _ => 0.0,
            };
            m.put_pixel(x + l, y + t, Luma([(v * 255.0).round() as u8]));
        }
    }
    m
}

// ---------------------------------------------------------------- Image Size

/// Image Size: the width and height of each, and how many pictures (or masks) there are, or how many frames each video has.
pub fn size(ins: &[Option<Data>]) -> Result<LocalOut, String> {
    let numbers = |v: Vec<f64>| Some(Data::Number(v));
    match ins.first() {
        Some(Some(Data::Image(v) | Data::Mask(v))) if !v.is_empty() => out(vec![numbers(v.iter().map(|x| f64::from(x.w)).collect()), numbers(v.iter().map(|x| f64::from(x.h)).collect()), numbers(vec![v.len() as f64])]),
        Some(Some(Data::Video(v))) if !v.is_empty() => {
            let bin = need_ffmpeg()?;
            let all = v.iter().map(|(path, _)| video_info(&bin, path, true)).collect::<Result<Vec<_>, _>>()?;
            out(vec![numbers(all.iter().map(|i| f64::from(i.0.0)).collect()), numbers(all.iter().map(|i| f64::from(i.0.1)).collect()), numbers(all.iter().map(|i| i.1 as f64).collect())])
        }
        _ => Err("少一张图".into()),
    }
}

/// How wide and high a video shows, and how many frames it has (`count`; it is read through for that).
fn video_info(bin: &Path, file: &Path, count: bool) -> Result<((u32, u32), usize), String> {
    let mut c = crate::proc::command(bin.with_file_name(if cfg!(windows) { "ffprobe.exe" } else { "ffprobe" }));
    c.args(["-v", "error", "-select_streams", "v:0"]);
    if count {
        c.arg("-count_packets");
    }
    c.args(["-show_entries", "stream=width,height,nb_read_packets:stream_tags=rotate:stream_side_data=rotation", "-of", "default=noprint_wrappers=1"]).arg(file);
    let said = c.stdin(Stdio::null()).output().ok().map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default();
    told(&said).ok_or_else(|| format!("读不出 {} 的宽高（要 ffprobe，和 ffmpeg 一起装的）", file.display()))
}

/// What ffprobe says of a video. (One filmed upright is stored lying, with a quarter turn that ffmpeg makes as it reads it.)
fn told(said: &str) -> Option<((u32, u32), usize)> {
    let of = |keys: &[&str]| said.lines().find_map(|l| l.trim().split_once('=').filter(|(k, _)| keys.contains(k)).and_then(|(_, v)| v.trim().parse::<f64>().ok()));
    let (w, h) = (of(&["width"])? as u32, of(&["height"])? as u32);
    let quarters = (of(&["rotation", "TAG:rotate"]).unwrap_or(0.0) / 90.0).round() as i64;
    let size = if quarters.rem_euclid(2) == 1 { (h, w) } else { (w, h) };
    (w > 0 && h > 0).then_some((size, of(&["nb_read_packets"]).unwrap_or(0.0) as usize))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    fn params(v: &[(&str, Value)]) -> Params {
        v.iter().map(|(k, v)| ((*k).to_owned(), v.clone())).collect()
    }

    /// Where a Resize goes: every way of telling the size, on a picture's sides and on a video's, which are even.
    #[test]
    fn every_way_to_tell_a_size() {
        let to = |v: &[(&str, Value)], from: (u32, u32), least: u32| resize(&params(v), from, least).map(|c| c.size(from));
        let size = |w: i32, h: i32| [("mode", json!("宽高")), ("width", json!(w)), ("height", json!(h)), ("multiple", json!(1))];
        assert_eq!(to(&size(640, 0), (1000, 667), 1), Ok((640, 427)));
        assert_eq!(to(&size(0, 427), (1000, 667), 1), Ok((640, 427)));
        assert_eq!(to(&size(0, 0), (1001, 667), 1), Ok((1001, 667)));
        assert_eq!(to(&size(0, 0), (1001, 667), 2), Ok((1000, 668)), "the nearest even ones");
        assert_eq!(to(&size(641, 0), (1000, 667), 2), Ok((640, 428)));
        for (way, key, v, one, video) in [
            ("倍数", "factor", 0.5, (501, 334), (500, 334)),
            ("最长边", "side", 512.0, (512, 341), (512, 340)),
            ("最短边", "side", 512.0, (769, 512), (770, 512)),
            ("总像素", "megapixels", 0.25, (628, 418), (628, 418)),
        ] {
            let p = [("mode", json!(way)), (key, json!(v)), ("multiple", json!(1))];
            assert_eq!((to(&p, (1002, 667), 1), to(&p, (1002, 667), 2)), (Ok(one), Ok(video)), "{way}");
            let p = [("mode", json!(way)), (key, json!(v)), ("multiple", json!(64))];
            let (w, h) = to(&p, (1002, 667), 1).unwrap();
            assert!(w % 64 == 0 && h % 64 == 0 && w.abs_diff(one.0) <= 32 && h.abs_diff(one.1) <= 32, "{way}: {w} {h}");
        }
        // (an odd multiple for a video: twice it)
        assert_eq!(to(&[("mode", json!("倍数")), ("factor", json!(1.0)), ("multiple", json!(5))], (1002, 667), 2), Ok((1000, 670)));
        // (never past the most there may be; what would be is said)
        assert_eq!(to(&[("mode", json!("最长边")), ("side", json!(16384)), ("multiple", json!(100))], (400, 200), 1), Ok((16300, 8200)));
        assert!(to(&[("mode", json!("倍数")), ("factor", json!(16)), ("multiple", json!(1))], (4096, 100), 1).unwrap_err().contains("65536"));
        assert_eq!(to(&[("mode", json!("倍数")), ("factor", json!(0.01)), ("multiple", json!(1))], (30, 30), 1), Ok((1, 1)));
    }

    /// Another ratio: cut to it, stretched, or whole with something around it.
    #[test]
    fn another_ratio_is_cut_stretched_or_filled() {
        let img = RgbaImage::from_fn(40, 20, |x, _| if x < 10 { Rgba([255, 0, 0, 255]) } else if x < 30 { Rgba([0, 255, 0, 255]) } else { Rgba([0, 0, 255, 255]) });
        let run = |fit: &str| {
            let p = params(&[("mode", json!("宽高")), ("width", json!(20)), ("height", json!(20)), ("fit", json!(fit)), ("multiple", json!(1)), ("method", json!("nearest-exact"))]);
            let c = resize(&p, (40, 20), 1).unwrap();
            (c.picture(&img, [9, 9, 9, 255]), c.mask(&GrayImage::from_pixel(40, 20, Luma([255]))))
        };
        let (cut, _) = run("裁剪");
        assert!(cut.dimensions() == (20, 20) && cut.pixels().all(|p| p[1] == 255), "only the middle");
        let (stretched, _) = run("拉伸");
        assert_eq!((stretched[(0, 0)][0], stretched[(10, 0)][1], stretched[(19, 0)][2]), (255, 255, 255));
        let (filled, mask) = run("填充");
        assert_eq!((filled[(0, 0)].0, filled[(0, 5)].0, filled[(19, 14)].0, filled[(19, 15)].0), ([9, 9, 9, 255], [255, 0, 0, 255], [0, 0, 255, 255], [9, 9, 9, 255]));
        assert_eq!((mask[(0, 4)][0], mask[(0, 5)][0], mask[(19, 14)][0], mask[(19, 15)][0]), (0, 255, 255, 0), "what is added is not masked");
        assert_eq!((inside((100, 100), (30, 50)), inside((3, 900), (30, 30)), inside((49, 49), (512, 512))), ((30, 30), (1, 30), (512, 512)));
    }

    /// What ffmpeg is told to do to a video is what is done to a picture.
    #[test]
    fn a_video_s_filters() {
        let of = |op: Do, v: &[(&str, Value)], from: (u32, u32), fill: [u8; 4]| change(op, &params(v), from, None, 2).unwrap().filter(from, fill);
        let size = |fit: &str, w: i32, h: i32| [("mode", json!("宽高")), ("width", json!(w)), ("height", json!(h)), ("fit", json!(fit)), ("multiple", json!(1)), ("method", json!("lanczos"))];
        let said = |s: &str| Some(s.to_owned());
        assert_eq!(of(Do::Resize, &size("拉伸", 640, 640), (1920, 1080), [0; 4]), said("scale=640:640:flags=lanczos,setsar=1"));
        assert_eq!(of(Do::Resize, &size("裁剪", 640, 640), (1920, 1080), [0; 4]), said("crop=1080:1080:420:0,scale=640:640:flags=lanczos,setsar=1"));
        assert_eq!(of(Do::Resize, &size("裁剪", 1080, 1080), (1920, 1080), [0; 4]), said("crop=1080:1080:420:0,scale=1080:1080:flags=lanczos,setsar=1"));
        assert_eq!(of(Do::Resize, &size("填充", 640, 640), (1920, 1080), [255, 128, 0, 255]), said("scale=640:360:flags=lanczos,setsar=1,pad=640:640:0:140:color=0xff8000"));
        assert_eq!(of(Do::Resize, &size("裁剪", 1920, 1080), (1920, 1080), [0; 4]), None, "nothing to do");
        assert_eq!(of(Do::Resize, &size("裁剪", 0, 0), (1921, 1080), [0; 4]), said("scale=1920:1080:flags=lanczos,setsar=1"), "an odd size is made even");
        let crop = |v: &[(&str, Value)]| of(Do::ImageCrop, v, (1920, 1080), [0; 4]);
        assert_eq!(crop(&[("mode", json!("坐标")), ("x", json!(11)), ("y", json!(4)), ("width", json!(301)), ("height", json!(0))]), said("crop=302:1076:10:4"), "even, and all that was asked for");
        assert_eq!(crop(&[("mode", json!("居中")), ("width", json!(1080)), ("height", json!(1080))]), said("crop=1080:1080:420:0"));
        assert_eq!(crop(&[("mode", json!("居中")), ("width", json!(4000)), ("height", json!(0))]), None);
        let turn = |r: &str, f: &str, from: (u32, u32)| of(Do::RotateFlip, &[("rotate", json!(r)), ("flip", json!(f))], from, [0; 4]);
        assert_eq!(turn("不旋转", "不翻转", (1920, 1080)), None);
        assert_eq!(turn("顺时针 90°", "水平", (1920, 1080)), said("transpose=clock,hflip"));
        assert_eq!(turn("逆时针 90°", "不翻转", (1919, 1080)), said("transpose=cclock,crop=1080:1918:0:0"));
        assert_eq!(turn("180°", "垂直", (64, 64)), said("hflip,vflip,vflip"));
        // (a mask of a video's frame, around what it covers)
        let spot = GrayImage::from_fn(100, 60, |x, y| Luma([if (31..44).contains(&x) && (11..20).contains(&y) { 255 } else { 0 }]));
        let c = change(Do::ImageCrop, &params(&[("mode", json!("遮罩范围")), ("padding", json!(2))]), (100, 60), Some(&spot), 2).unwrap();
        assert_eq!(c, Change::Cut { at: (28, 8), size: (18, 14) }, "29–46 × 9–22, to even");
        assert_eq!(c.mask(&spot).dimensions(), (18, 14));
    }

    #[test]
    fn what_ffprobe_says_of_a_video() {
        assert_eq!(told("width=1920\nheight=1080\nnb_read_packets=300\n"), Some(((1920, 1080), 300)));
        assert_eq!(told("width=1920\r\nheight=1080\r\nnb_read_packets=N/A\r\nrotation=-90\r\n"), Some(((1080, 1920), 0)));
        assert_eq!(told("width=1920\nheight=1080\nTAG:rotate=180\n"), Some(((1920, 1080), 0)));
        assert_eq!((told(""), told("width=0\nheight=0\n")), (None, None));
    }

    /// The canvas grown: by pixels, by a factor, to a multiple; a colour, the picture mirrored or its edge drawn on; the mask white there.
    #[test]
    fn a_canvas_grows() {
        let img = RgbaImage::from_fn(4, 2, |x, y| Rgba([x as u8 * 60, y as u8 * 100, 0, 255]));
        let grown = |v: &[(&str, Value)]| {
            let p = params(v);
            sides(&p, (4, 2)).and_then(|s| Ok((expanded(&img, s, &p, Rgba)?, edge_mask((4, 2), s, num_of(&p, "feather") as u32))))
        };
        let (o, m) = grown(&[("mode", json!("取整到倍数")), ("multiple", json!(3)), ("fill", json!("镜像"))]).unwrap();
        assert_eq!((o.dimensions(), o[(0, 1)][0], o[(5, 1)][0]), ((6, 3), 60, 120), "mirrored without the edge");
        assert_eq!((m[(0, 0)][0], m[(1, 0)][0], m[(1, 2)][0]), (255, 0, 255), "one below, one on each side");
        let (o, _) = grown(&[("mode", json!("倍数")), ("factor", json!(2.0)), ("fill", json!("边缘延伸"))]).unwrap();
        assert_eq!((o.dimensions(), o[(0, 0)].0, o[(7, 3)].0), ((8, 4), [0, 0, 0, 255], [180, 100, 0, 255]));
        let (o, m) = grown(&[("mode", json!("像素")), ("right", json!(2)), ("color", json!("")), ("feather", json!(4))]).unwrap();
        assert_eq!((o[(3, 0)].0, o[(4, 0)].0), ([180, 0, 0, 255], [0; 4]), "no colour: clear");
        assert_eq!((0..6).map(|x| m[(x, 0)][0]).collect::<Vec<_>>(), [0, 16, 64, 143, 255, 255], "reaching in from where it was widened, however small the picture");
        assert!(grown(&[("mode", json!("像素")), ("left", json!(16384))]).unwrap_err().contains("16388"));
        assert!(grown(&[("mode", json!("像素")), ("left", json!(1)), ("color", json!("red"))]).is_err());
    }
}
