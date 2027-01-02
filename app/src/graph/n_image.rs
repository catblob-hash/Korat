//! The image and mask nodes that ask no model: what changes a picture's frame (`frame`), what puts pictures together (`layer`), and here the
//! rest: colours, filters, channels and transparency, tiles, text, masks. Many are ComfyUI's (nodes.py, nodes_mask, nodes_morphology,
//! nodes_canny, nodes_images, nodes_post_processing, nodes_text_overlay and the image ones of nodes_dataset), ported: pictures are worked
//! on as floats 0…1 as ComfyUI's tensors; a picture with no see-through pixel is ComfyUI's 3-channel one (its alpha is left alone), else
//! the 4-channel one. Python's rounding (half to even) is kept where sizes are worked out.

mod frame;
mod layer;
mod lit;
mod pano;

use image::{GrayImage, Luma, Rgba, RgbaImage};
use serde_json::Value;

use super::local::{Dirs, LocalOut, Nums, cyc, image_out, images_at, imgs_at, imgs_out, lit_at, mask_out, masks_at, matching, num_of, parse_color, str_of, via_rgba};
use super::{Data, Do, Params};
use crate::light::{self, Img, Light, Tone};
use crate::ops;

pub const MORPH_OPS: &[&str] = &["腐蚀", "膨胀", "开运算", "闭运算", "形态学梯度", "黑帽", "顶帽"];
pub const DITHERS: &[&str] = &["不抖动", "Floyd-Steinberg", "Bayer 2", "Bayer 4", "Bayer 8", "Bayer 16"];
pub const TRANSFERS: &[&str] = &["Reinhard", "MKL", "直方图匹配", "小波"];
/// Color Transfer: what the pictures' own colours are measured on.
pub const STATS: &[&str] = &["逐张", "整批", "指定一张"];
/// Split Channels / Merge Channels.
pub const CHANNELS: &[&str] = &["RGB", "YUV"];
/// Image to Mask's: the lightness, a channel, or how near a colour is.
pub const MASK_CHANNELS: &[&str] = &["亮度", "红", "绿", "蓝", "Alpha", "颜色"];
/// Join Alpha: what the mask's white is.
pub const WHITES: &[&str] = &["透明", "不透明"];
/// Convert SDR to HDR: codes for a screen, or the light itself.
const ENCODINGS: &[&str] = &["Rec.2020 HLG", "线性（32 位浮点）"];
/// Convert HDR to SDR.
const TONES: &[(&str, Tone)] = &[("自动", Tone::Look), ("Reinhard", Tone::Reinhard), ("ACES", Tone::Aces), ("截断", Tone::Clip)];
pub const POSITIONS: &[&str] = &["上", "中间", "下"];
pub const ALIGNS: &[&str] = &["左", "居中", "右"];
const PICTURES: [&str; 8] = ["图像1", "图像2", "图像3", "图像4", "图像5", "图像6", "图像7", "图像8"];

/// Mask Math's operations, `ops::MASK_OPS` in its order.
const MASK_COMBINE: &[&str] = &["相乘", "相加", "相减", "与", "或", "异或"];

/// Which of its choices an option has (one that is not among them: the first).
fn choice(p: &Params, key: &str, of: &[&str]) -> usize {
    let is = str_of(p, key);
    of.iter().position(|c| *c == is).unwrap_or(0)
}

/// The colour of a ground: "" is a clear one.
fn fill_of(s: &str) -> Result<[u8; 4], String> {
    if s.trim().is_empty() {
        return Ok([0; 4]);
    }
    parse_color(s).map(|[r, g, b]| [r, g, b, 255])
}

// ---------------------------------------------------------------- floats

/// A picture as floats 0…1, `c` channels a pixel (3: it has no see-through pixel; 4: it has).
#[derive(Clone, Debug, PartialEq)]
pub struct F {
    pub w: usize,
    pub h: usize,
    pub c: usize,
    pub d: Vec<f32>,
}

impl F {
    pub fn of(img: &RgbaImage) -> F {
        let opaque = img.pixels().all(|p| p[3] == 255);
        F::with(img, if opaque { 3 } else { 4 })
    }
    pub fn with(img: &RgbaImage, c: usize) -> F {
        let (w, h) = (img.width() as usize, img.height() as usize);
        let mut d = Vec::with_capacity(w * h * c);
        for p in img.pixels() {
            d.extend(p.0[..c].iter().map(|v| *v as f32 / 255.0));
        }
        F { w, h, c, d }
    }
    pub fn new(w: usize, h: usize, c: usize, v: f32) -> F {
        F { w, h, c, d: vec![v; w * h * c] }
    }
    pub fn at(&self, x: usize, y: usize, ch: usize) -> f32 {
        self.d[(y * self.w + x) * self.c + ch]
    }
    pub fn set(&mut self, x: usize, y: usize, ch: usize, v: f32) {
        self.d[(y * self.w + x) * self.c + ch] = v;
    }
    /// Back to a picture: clamped, rounded (3 channels: opaque).
    pub fn img(&self) -> RgbaImage {
        let u = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        RgbaImage::from_fn(self.w as u32, self.h as u32, |x, y| {
            let i = (y as usize * self.w + x as usize) * self.c;
            match self.c {
                1 => Rgba([u(self.d[i]), u(self.d[i]), u(self.d[i]), 255]),
                3 => Rgba([u(self.d[i]), u(self.d[i + 1]), u(self.d[i + 2]), 255]),
                _ => Rgba([u(self.d[i]), u(self.d[i + 1]), u(self.d[i + 2]), u(self.d[i + 3])]),
            }
        })
    }
    /// One channel as a plane.
    pub fn plane(&self, ch: usize) -> Vec<f32> {
        self.d.iter().skip(ch).step_by(self.c).copied().collect()
    }
    pub fn from_planes(w: usize, h: usize, planes: &[Vec<f32>]) -> F {
        let c = planes.len();
        let mut d = vec![0.0; w * h * c];
        for (ch, p) in planes.iter().enumerate() {
            for (i, v) in p.iter().enumerate() {
                d[i * c + ch] = *v;
            }
        }
        F { w, h, c, d }
    }
}

pub fn mask_f(m: &GrayImage) -> Vec<f32> {
    m.as_raw().iter().map(|v| *v as f32 / 255.0).collect()
}

pub fn mask_of(w: usize, h: usize, v: &[f32]) -> GrayImage {
    GrayImage::from_raw(w as u32, h as u32, v.iter().map(|x| (x.clamp(0.0, 1.0) * 255.0).round() as u8).collect()).unwrap_or_else(|| GrayImage::new(1, 1))
}

/// A grey picture of a plane (each of R, G, B the value).
pub fn grey_img(w: usize, h: usize, p: &[f32]) -> RgbaImage {
    F::from_planes(w, h, &[p.to_vec(), p.to_vec(), p.to_vec()]).img()
}

/// torch's "reflect" padding: an index outside 0..n mirrored without repeating the edge.
fn reflect(i: i64, n: usize) -> usize {
    let n = n as i64;
    if n == 1 {
        return 0;
    }
    let period = 2 * (n - 1);
    let m = i.rem_euclid(period);
    (if m < n { m } else { period - m }) as usize
}

/// `f` of each row of `n` floats of `out` (which one, the row), on all cores where it is much work.
fn rows(out: &mut [f32], n: usize, taps: usize, f: impl Fn(usize, &mut [f32]) + Sync) {
    let all = out.len() / n.max(1);
    let threads = if out.len() * taps < 1 << 22 { 1 } else { crate::mesh::raster::threads().min(all) };
    if threads <= 1 {
        return out.chunks_exact_mut(n).enumerate().for_each(|(y, row)| f(y, row));
    }
    let band = all.div_ceil(threads);
    std::thread::scope(|s| {
        for (k, part) in out.chunks_mut(band * n).enumerate() {
            let f = &f;
            s.spawn(move || part.chunks_exact_mut(n).enumerate().for_each(|(y, row)| f(k * band + y, row)));
        }
    });
}

/// A separable filter over each plane of `f` (taps centred, border by `edge`). A row goes into a copy padded by `edge`
/// once (columns need none: whole rows are read), and each tap is one multiply-add over the whole row; every value still
/// sums its taps in their order from 0, so the floats are those of a tap-by-tap loop. Channels from `chans` on are
/// carried over as they are.
fn separable(f: &F, taps: &[f32], chans: usize, edge: fn(i64, usize) -> usize) -> F {
    let r = taps.len() / 2;
    let (w, h, c) = (f.w, f.h, f.c);
    let n = w * c;
    let mut tmp = vec![0f32; f.d.len()];
    let mut out = F { w, h, c, d: vec![0.0; f.d.len()] };
    if n == 0 || h == 0 {
        return out;
    }
    let keep = |dst: &mut [f32], src: &[f32]| {
        if chans < c {
            for (d, s) in dst.chunks_exact_mut(c).zip(src.chunks_exact(c)) {
                d[chans..].copy_from_slice(&s[chans..]);
            }
        }
    };
    rows(&mut tmp, n, taps.len(), |y, acc| {
        let row = &f.d[y * n..(y + 1) * n];
        let mut pad = vec![0f32; (w + 2 * r) * c];
        for (j, p) in pad.chunks_exact_mut(c).enumerate() {
            let at = edge(j as i64 - r as i64, w) * c;
            p.copy_from_slice(&row[at..at + c]);
        }
        for (k, t) in taps.iter().enumerate() {
            for (a, v) in acc.iter_mut().zip(&pad[k * c..k * c + n]) {
                *a += t * v;
            }
        }
        keep(acc, row);
    });
    rows(&mut out.d, n, taps.len(), |y, acc| {
        for (k, t) in taps.iter().enumerate() {
            let at = edge(y as i64 + k as i64 - r as i64, h) * n;
            for (a, v) in acc.iter_mut().zip(&tmp[at..at + n]) {
                *a += t * v;
            }
        }
        keep(acc, &tmp[y * n..(y + 1) * n]);
    });
    out
}

/// The taps of a gaussian of `sigma` pixels, summing to 1 (cut off at 2.5 sigma).
fn gauss_px(sigma: f32) -> Vec<f32> {
    let r = (sigma * 2.5).ceil().max(1.0) as i64;
    // (told by how far in the window a tap is, not in pixels: the floats Adjust's blur always had)
    let s = (sigma / r as f32).max(1e-3);
    let taps: Vec<f32> = (-r..=r).map(|i| (-(i as f32 / r as f32).powi(2) / (2.0 * s * s)).exp()).collect();
    let sum: f32 = taps.iter().sum();
    taps.iter().map(|t| t / sum).collect()
}

/// A picture blurred by a gaussian of `sigma` pixels, 0 to 255 a channel, mirrored at the edges. One with clear parts is blurred as it shows:
/// a clear pixel's colour is not mixed in, and its transparency is blurred too.
fn blurred(img: &RgbaImage, sigma: f32) -> F {
    let clear = img.pixels().any(|p| p[3] != 255);
    let (w, h, c) = (img.width() as usize, img.height() as usize, if clear { 4 } else { 3 });
    let mut d = Vec::with_capacity(w * h * c);
    for p in img.pixels() {
        let a = f32::from(p[3]) / 255.0;
        d.extend((0..3).map(|k| if clear { f32::from(p[k]) * a } else { f32::from(p[k]) }));
        d.extend(clear.then_some(f32::from(p[3])));
    }
    let mut f = separable(&F { w, h, c, d }, &gauss_px(sigma), c, reflect);
    if clear {
        for p in f.d.chunks_exact_mut(4) {
            let a = p[3] / 255.0;
            (0..3).for_each(|k| p[k] = if a > 1e-5 { p[k] / a } else { 0.0 });
        }
    }
    f
}

fn to_u8(v: f32) -> u8 {
    v.round().clamp(0.0, 255.0) as u8
}

/// Blur.
pub fn blur(img: &RgbaImage, sigma: f32) -> RgbaImage {
    if sigma <= 0.0 {
        return img.clone();
    }
    let b = blurred(img, sigma);
    let mut o = img.clone();
    for (p, v) in o.pixels_mut().zip(b.d.chunks_exact(b.c)) {
        for (c, v) in p.0.iter_mut().zip(v) {
            *c = to_u8(*v);
        }
    }
    o
}

/// Sharpen (an unsharp mask): what a blur takes away put on once more, `amount` times. The transparency stays.
pub fn sharpen(img: &RgbaImage, sigma: f32, amount: f32) -> RgbaImage {
    if sigma <= 0.0 || amount == 0.0 {
        return img.clone();
    }
    let b = blurred(img, sigma);
    let mut o = img.clone();
    for (p, v) in o.pixels_mut().zip(b.d.chunks_exact(b.c)) {
        if p[3] > 0 {
            for (c, v) in p.0[..3].iter_mut().zip(v) {
                let x = f32::from(*c);
                *c = to_u8(x + amount * (x - v));
            }
        }
    }
    o
}

/// Adjust Color: exposure, brightness, contrast, saturation, then inverted (the defaults change nothing).
fn adjust(img: &RgbaImage, p: &Params) -> RgbaImage {
    let num = |k: &str, d: f64| p.get(k).and_then(Value::as_f64).unwrap_or(d) as f32;
    let mut out = img.clone();
    let ev = num("exposure", 0.0);
    if ev != 0.0 {
        // (as a camera would have: of the light, not of the numbers)
        let to: [u8; 256] = std::array::from_fn(|i| (lin_srgb(srgb_lin(i as f32 / 255.0) * ev.exp2()) * 255.0).round() as u8);
        out.pixels_mut().for_each(|px| px.0[..3].iter_mut().for_each(|c| *c = to[*c as usize]));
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
        for px in out.pixels_mut() {
            px.0[..3].iter_mut().for_each(|c| *c = 255 - *c);
        }
    }
    out
}

/// Adjust Mask: threshold, grow, feather, invert, in that order (the defaults change nothing).
fn mask_adjust(m: &GrayImage, p: &Params) -> GrayImage {
    let num = |k: &str| num_of(p, k);
    let mut m = m.clone();
    let t = num("threshold");
    if t > 0.0 {
        m = ops::threshold_mask(&m, t as f32);
    }
    let grow = num("grow") as i32;
    if grow != 0 {
        m = ops::grow_mask(&m, grow, true);
    }
    let feather = num("feather") as f32;
    if feather > 0.0 {
        m = image::imageops::blur(&m, feather);
    }
    if p.get("invert").and_then(Value::as_bool).unwrap_or(false) {
        m = ops::invert_mask(&m);
    }
    m
}

// ---------------------------------------------------------------- random numbers

/// numpy's legacy RandomState (MT19937), for the nodes that draw as ComfyUI's do.
pub struct Mt {
    mt: [u32; 624],
    i: usize,
}

impl Mt {
    pub fn new(seed: u64) -> Mt {
        // (ComfyUI seeds with seed % (2**32 - 1))
        let s = (seed % 0xFFFF_FFFF) as u32;
        let mut mt = [0u32; 624];
        mt[0] = s;
        for i in 1..624 {
            mt[i] = 1_812_433_253u32.wrapping_mul(mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_add(i as u32);
        }
        Mt { mt, i: 624 }
    }
    pub fn next_u32(&mut self) -> u32 {
        if self.i >= 624 {
            for k in 0..624 {
                let y = (self.mt[k] & 0x8000_0000) | (self.mt[(k + 1) % 624] & 0x7fff_ffff);
                let mut v = self.mt[(k + 397) % 624] ^ (y >> 1);
                if y & 1 != 0 {
                    v ^= 0x9908_b0df;
                }
                self.mt[k] = v;
            }
            self.i = 0;
        }
        let mut y = self.mt[self.i];
        self.i += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }
    /// A whole number 0..=max (numpy's masked rejection).
    pub fn interval(&mut self, max: u32) -> u32 {
        if max == 0 {
            return 0;
        }
        let mut mask = max;
        for s in [1, 2, 4, 8, 16] {
            mask |= mask >> s;
        }
        loop {
            let v = self.next_u32() & mask;
            if v <= max {
                return v;
            }
        }
    }
    /// `randint(0, n)`.
    pub fn randint(&mut self, n: u32) -> u32 {
        self.interval(n.saturating_sub(1))
    }
    /// `permutation(n)`.
    pub fn permutation(&mut self, n: usize) -> Vec<usize> {
        let mut a: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = self.interval(i as u32) as usize;
            a.swap(i, j);
        }
        a
    }
    /// A normal number (Box–Muller on 53-bit uniforms).
    pub fn gauss(&mut self) -> f64 {
        let u = |m: &mut Mt| {
            let a = (m.next_u32() >> 5) as f64;
            let b = (m.next_u32() >> 6) as f64;
            (a * 67_108_864.0 + b) / 9_007_199_254_740_992.0
        };
        let (u1, u2) = (u(self).max(1e-300), u(self));
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

// ---------------------------------------------------------------- run

fn out(outs: Vec<Option<Data>>) -> Result<LocalOut, String> {
    Ok(LocalOut { outs, shown: Vec::new(), texts: Vec::new() })
}

pub fn run(op: Do, nums: &Nums, ins: &[Option<Data>], dirs: &Dirs) -> Result<LocalOut, String> {
    let made = run_op(op, nums, ins, dirs)?;
    // (what works on the pixels alone and has a mask works where that is white)
    match op {
        Do::AdjustColor | Do::GaussBlur | Do::Unsharp | Do::AddNoise | Do::Quantize => where_white(made, ins, 1),
        Do::ColorTransfer => where_white(made, ins, 2),
        _ => Ok(made),
    }
}

/// What was made of pictures, where their mask (input `at`) is white; elsewhere they are as they were.
fn where_white(made: LocalOut, ins: &[Option<Data>], at: usize) -> Result<LocalOut, String> {
    let Some(masks) = masks_at(ins, at).filter(|v| !v.is_empty()) else { return Ok(made) };
    let (was, new) = (imgs_at(ins, 0).unwrap_or_default(), imgs_at(&made.outs, 0).unwrap_or_default());
    let one = |k: usize| {
        let (a, mut o) = (cyc(&was, k), cyc(&new, k).clone());
        let m = matching(cyc(&masks, k), a.size())?;
        match (&mut o, a) {
            (Img::Byte(o), Img::Byte(a)) => {
                for ((q, p), m) in o.pixels_mut().zip(a.pixels()).zip(m.pixels()) {
                    let m = u32::from(m[0]);
                    *q = Rgba(std::array::from_fn(|c| ((u32::from(q[c]) * m + u32::from(p[c]) * (255 - m) + 127) / 255) as u8));
                }
            }
            (Img::Light(o), Img::Light(a)) => {
                for ((q, p), m) in o.img.pixels_mut().zip(a.img.pixels()).zip(m.pixels()) {
                    let m = f32::from(m[0]) / 255.0;
                    *q = Rgba(std::array::from_fn(|c| q[c] * m + p[c] * (1.0 - m)));
                }
            }
            // (what these nodes make is of the kind that came in)
            _ => {}
        }
        Ok(o)
    };
    out(vec![imgs_out((0..new.len().max(masks.len())).map(one).collect::<Result<_, String>>()?)])
}

fn run_op(op: Do, nums: &Nums, ins: &[Option<Data>], dirs: &Dirs) -> Result<LocalOut, String> {
    let need_images = |i: usize, what: &str| images_at(ins, i).filter(|v| !v.is_empty()).ok_or_else(|| format!("少{what}"));
    let need_masks = |i: usize, what: &str| masks_at(ins, i).filter(|v| !v.is_empty()).ok_or_else(|| format!("少{what}"));
    let p0 = nums.params(0);
    let s = |p: &Params, k: &str| str_of(p, k);
    let u = |p: &Params, k: &str| num_of(p, k).max(0.0) as usize;
    // (one picture in, one out, item by item with the numbers)
    let each = |f: &dyn Fn(&RgbaImage, &Params) -> Result<RgbaImage, String>| -> Result<LocalOut, String> {
        let imgs = need_images(0, "一张图")?;
        let v = (0..imgs.len().max(nums.len())).map(|k| f(cyc(&imgs, k), &nums.params(k))).collect::<Result<Vec<_>, _>>()?;
        out(vec![image_out(v)])
    };
    // (the same where one of light has work of its own)
    let need_imgs = |i: usize, what: &str| imgs_at(ins, i).filter(|v| !v.is_empty()).ok_or_else(|| format!("少{what}"));
    let both = |f: &dyn Fn(&RgbaImage, &Params) -> Result<RgbaImage, String>, g: &dyn Fn(&Light, &Params) -> Result<Img, String>| -> Result<LocalOut, String> {
        let imgs = need_imgs(0, "一张图")?;
        let one = |k: usize| match cyc(&imgs, k) {
            Img::Byte(i) => f(i, &nums.params(k)).map(Img::Byte),
            Img::Light(l) => g(l, &nums.params(k)),
        };
        out(vec![imgs_out((0..imgs.len().max(nums.len())).map(one).collect::<Result<_, _>>()?)])
    };
    if matches!(op, Do::AddNoise | Do::Quantize | Do::ColorTransfer | Do::SdrToHdr) && lit_at(ins, 0) {
        return Err(if op == Do::SdrToHdr { "接进来的已经是 HDR 图像了".into() } else { lit::EIGHT.into() });
    }
    match op {
        Do::Resize | Do::ImageCrop | Do::RotateFlip => frame::run(op, nums, ins, dirs),
        Do::ExpandCanvas => frame::expand(nums, ins),
        Do::ImageSize => frame::size(ins),
        Do::Layer => layer::run(nums, ins),
        Do::StitchImages => layer::stitch_all(nums, ins, PICTURES.len()),
        Do::PanoView | Do::PanoJoin | Do::PanoTurn => pano::run(op, nums, ins),
        Do::AdjustColor => both(&|img, p| Ok(adjust(img, p)), &|l, p| lit::adjust(l, p).map(Img::Light)),
        Do::GaussBlur => both(&|img, p| Ok(blur(img, num_of(p, "radius") as f32)), &|l, p| Ok(Img::Light(lit::blur(l, num_of(p, "radius") as f32)))),
        Do::Unsharp => {
            let how = |p: &Params| (num_of(p, "radius") as f32, num_of(p, "strength") as f32);
            both(&|img, p| Ok(sharpen(img, how(p).0, how(p).1)), &|l, p| Ok(Img::Light(lit::sharpen(l, how(p).0, how(p).1))))
        }
        Do::HdrToSdr => {
            let to = |l: &Light, p: &Params| {
                let is = str_of(p, "tone");
                l.toned(TONES.iter().find(|t| t.0 == is).map_or(Tone::Look, |t| t.1), num_of(p, "exposure") as f32)
            };
            both(&|img, p| Ok(to(&Light::exposed(Light::of(img, 1.0).img), p)), &|l, p| Ok(Img::Byte(to(l, p))))
        }
        Do::SolidImage => {
            let one = |p: &Params| parse_color(&s(p, "color")).map(|[r, g, b]| RgbaImage::from_pixel(u(p, "width").max(1) as u32, u(p, "height").max(1) as u32, Rgba([r, g, b, 255])));
            out(vec![image_out((0..nums.len().max(1)).map(|k| one(&nums.params(k))).collect::<Result<_, _>>()?)])
        }
        Do::Quantize => each(&|img, p| Ok(quantize(img, u(p, "colors").clamp(1, 256), choice(p, "dither", DITHERS)))),
        Do::ColorTransfer => {
            let target = need_images(0, "图像")?;
            let refs = need_images(1, "参考图像")?;
            let (method, stats) = (choice(&p0, "method", TRANSFERS), choice(&p0, "source_stats", STATS));
            out(vec![image_out(color_transfer(&target, &refs, method, stats, u(&p0, "target_index"), num_of(&p0, "strength") as f32))])
        }
        Do::Morphology => {
            let work = |f: &F, p: &Params| morphology(f, choice(p, "operation", MORPH_OPS), u(p, "kernel_size").max(1));
            match masks_at(ins, 0).filter(|v| !v.is_empty()) {
                Some(masks) => out(vec![mask_out(
                    (0..masks.len().max(nums.len()))
                        .map(|k| {
                            let m = cyc(&masks, k);
                            let (w, h) = (m.width() as usize, m.height() as usize);
                            mask_of(w, h, &work(&F { w, h, c: 1, d: mask_f(m) }, &nums.params(k)).d)
                        })
                        .collect(),
                )]),
                None => both(&|img, p| Ok(work(&F::of(img), p).img()), &|l, p| Ok(Img::Light(work(&F::lit(l), p).light(l.gain)))),
            }
        }
        Do::Canny => each(&|img, p| {
            let f = F::of(img);
            let e = canny(&f, num_of(p, "low_threshold") as f32, num_of(p, "high_threshold") as f32);
            Ok(grey_img(f.w, f.h, &e))
        }),
        Do::AddNoise => {
            let imgs = need_images(0, "一张图")?;
            let n = imgs.len().max(nums.len());
            // (one draw for the whole run, item after item, as one tensor of noise)
            let mut rng = Mt::new(num_of(&p0, "seed").max(0.0) as u64);
            let v = (0..n)
                .map(|k| {
                    let p = nums.params(k);
                    let mut f = F::with(cyc(&imgs, k), 4);
                    let st = num_of(&p, "strength") as f32;
                    for (i, x) in f.d.iter_mut().enumerate() {
                        let g = rng.gauss() as f32;
                        if i % 4 != 3 {
                            *x = (*x + st * g).clamp(0.0, 1.0);
                        }
                    }
                    f.img()
                })
                .collect();
            out(vec![image_out(v)])
        }
        Do::ChannelsSplit if lit_at(ins, 0) => {
            // (Y, U and V are of numbers from black to white)
            let imgs = need_imgs(0, "一张图")?;
            let n = imgs.len().max(nums.len());
            if (0..n).any(|k| choice(&nums.params(k), "space", CHANNELS) != 0) {
                return Err("HDR 图像只能分离成 R、G、B：要 Y、U、V，先用「HDR 转 SDR」".into());
            }
            let all: Vec<Light> = (0..n).map(|k| cyc(&imgs, k).light(1.0)).collect();
            let plane = |c: usize| imgs_out(all.iter().map(|l| Img::Light(lit::channel(l, c))).collect());
            out(vec![plane(0), plane(1), plane(2), mask_out(all.iter().map(lit::clear_of).collect())])
        }
        Do::ChannelsMerge if (0..3).any(|i| lit_at(ins, i)) => {
            let from = [need_imgs(0, "R / Y")?, need_imgs(1, "G / U")?, need_imgs(2, "B / V")?];
            let clear = masks_at(ins, 3).filter(|v| !v.is_empty());
            let n = from.iter().map(Vec::len).max().unwrap_or(0).max(clear.as_ref().map_or(0, Vec::len)).max(nums.len());
            let one = |k: usize| {
                if choice(&nums.params(k), "space", CHANNELS) != 0 {
                    return Err("HDR 图像只能按 R、G、B 合并：要 Y、U、V，先用「HDR 转 SDR」".to_owned());
                }
                let gain = from.iter().find_map(|v| cyc(v, k).gain()).unwrap_or(1.0);
                let (w, h) = cyc(&from[0], k).size();
                let planes: Vec<Vec<f32>> = from.iter().map(|v| light::scale(&cyc(v, k).light(gain).img, ops::Method::Bilinear, w, h, false).pixels().map(|p| (p[0] + p[1] + p[2]) / 3.0).collect()).collect();
                let mut l = F::from_planes(w as usize, h as usize, &planes).light(gain);
                if let Some(m) = &clear {
                    lit::cleared(&mut l, cyc(m, k), true);
                }
                Ok(Img::Light(l))
            };
            out(vec![imgs_out((0..n).map(one).collect::<Result<_, _>>()?)])
        }
        Do::ChannelsSplit => {
            let imgs = need_images(0, "一张图")?;
            let mut planes: [Vec<RgbaImage>; 3] = Default::default();
            for (k, img) in (0..imgs.len().max(nums.len())).map(|k| (k, cyc(&imgs, k))) {
                if choice(&nums.params(k), "space", CHANNELS) == 0 {
                    for (c, v) in planes.iter_mut().enumerate() {
                        v.push(RgbaImage::from_fn(img.width(), img.height(), |x, y| Rgba([img[(x, y)][c], img[(x, y)][c], img[(x, y)][c], 255])));
                    }
                    continue;
                }
                let f = F::with(img, 4);
                let (r, g, b) = (f.plane(0), f.plane(1), f.plane(2));
                let y: Vec<f32> = (0..r.len()).map(|i| 0.299 * r[i] + 0.587 * g[i] + 0.114 * b[i]).collect();
                let cb: Vec<f32> = (0..r.len()).map(|i| (b[i] - y[i]) * 0.564 + 0.5).collect();
                let cr: Vec<f32> = (0..r.len()).map(|i| (r[i] - y[i]) * 0.713 + 0.5).collect();
                for (v, p) in planes.iter_mut().zip([y, cb, cr]) {
                    v.push(grey_img(f.w, f.h, &p));
                }
            }
            let clear = (0..planes[0].len()).map(|k| clear_of(cyc(&imgs, k))).collect();
            let [a, b, c] = planes;
            out(vec![image_out(a), image_out(b), image_out(c), mask_out(clear)])
        }
        Do::ChannelsMerge => {
            let (a, b, c) = (need_images(0, "R / Y")?, need_images(1, "G / U")?, need_images(2, "B / V")?);
            let clear = masks_at(ins, 3).filter(|v| !v.is_empty());
            let n = a.len().max(b.len()).max(c.len()).max(clear.as_ref().map_or(0, Vec::len)).max(nums.len());
            let v = (0..n)
                .map(|k| {
                    let (w, h) = cyc(&a, k).dimensions();
                    let plane = |v: &[RgbaImage]| {
                        let img = cyc(v, k);
                        let f = F::with(&if img.dimensions() == (w, h) { img.clone() } else { ops::scale(img, ops::method("bilinear"), w, h, false) }, 3);
                        (0..f.w * f.h).map(|i| (f.d[i * 3] + f.d[i * 3 + 1] + f.d[i * 3 + 2]) / 3.0).collect::<Vec<f32>>()
                    };
                    let (p, q, r) = (plane(&a), plane(&b), plane(&c));
                    let mut o = if choice(&nums.params(k), "space", CHANNELS) == 0 {
                        F::from_planes(w as usize, h as usize, &[p, q, r]).img()
                    } else {
                        let red: Vec<f32> = (0..p.len()).map(|i| p[i] + 1.403 * (r[i] - 0.5)).collect();
                        let green: Vec<f32> = (0..p.len()).map(|i| p[i] - 0.714 * (r[i] - 0.5) - 0.344 * (q[i] - 0.5)).collect();
                        let blue: Vec<f32> = (0..p.len()).map(|i| p[i] + 1.773 * (q[i] - 0.5)).collect();
                        F::from_planes(w as usize, h as usize, &[red, green, blue]).img()
                    };
                    if let Some(m) = &clear {
                        cleared(&mut o, cyc(m, k), true);
                    }
                    o
                })
                .collect();
            out(vec![image_out(v)])
        }
        Do::SdrToHdr => {
            let imgs = need_images(0, "一张图")?;
            let one = |k: usize| {
                let (f, p) = (F::of(cyc(&imgs, k)), nums.params(k));
                let target = num_of(&p, "target_luminance") as f32;
                if choice(&p, "encoding", ENCODINGS) == 0 { Img::Byte(sdr_to_hdr(&f, target).img()) } else { Img::Light(Light::exposed(with_rgb(&f, &highlights(&f, target).0.iter().map(|v| prim(*v, &M2020_TO_709).map(|c| c.max(0.0))).collect::<Vec<_>>()).light(1.0).img)) }
            };
            out(vec![imgs_out((0..imgs.len().max(nums.len())).map(one).collect())])
        }
        Do::ColorSpace => both(&|img, p| color_space(&F::of(img), &s(p, "source"), &s(p, "destination")).map(|f| f.img()), &|l, p| {
            // (its numbers are light, whatever its primaries; what comes out has codes from 0 to 1, or is light again)
            let (from, to) = (s(p, "source"), s(p, "destination"));
            if from == "sRGB" {
                return Err("HDR 图像是线性的：源色彩空间选「线性 sRGB」或「ACEScg」".into());
            }
            let made = color_space(&F::lit(l), &from, &to)?;
            Ok(if matches!(to.as_str(), "线性 sRGB" | "ACEScg") || from == to { Img::Light(made.light(l.gain)) } else { Img::Byte(made.img()) })
        }),
        Do::SplitAlpha => {
            let imgs = need_imgs(0, "一张图")?;
            let one = |i: &Img| match i {
                Img::Byte(i) => (Img::Byte(F::with(i, 3).img()), clear_of(i)),
                Img::Light(l) => {
                    let mut o = l.clone();
                    o.img.pixels_mut().for_each(|p| p[3] = 1.0);
                    (Img::Light(o), lit::clear_of(l))
                }
            };
            let (rgb, clear) = imgs.iter().map(one).unzip();
            out(vec![imgs_out(rgb), mask_out(clear)])
        }
        Do::JoinAlpha => {
            let (imgs, masks) = (need_imgs(0, "一张图")?, need_masks(1, "遮罩")?);
            let one = |k: usize| {
                let mut o = cyc(&imgs, k).clone();
                let (m, white) = (cyc(&masks, k), choice(&nums.params(k), "white", WHITES) == 0);
                match &mut o {
                    Img::Byte(o) => cleared(o, m, white),
                    Img::Light(l) => lit::cleared(l, m, white),
                }
                o
            };
            out(vec![imgs_out((0..imgs.len().max(masks.len()).max(nums.len())).map(one).collect())])
        }
        Do::TileSplit => {
            let imgs = need_imgs(0, "一张图")?;
            let (tw, th, ov) = (u(&p0, "tile_width").max(1), u(&p0, "tile_height").max(1), u(&p0, "overlap"));
            let masks = masks_at(ins, 1).filter(|v| !v.is_empty());
            let (mut v, mut along) = (Vec::new(), Vec::new());
            for k in 0..imgs.len().max(masks.as_ref().map_or(0, Vec::len)) {
                let img = cyc(&imgs, k);
                let (iw, ih) = img.size();
                let mask = masks.as_ref().map(|m| matching(cyc(m, k), (iw, ih))).transpose()?;
                for (xs, ys, xe, ye) in tile_grid(iw as usize, ih as usize, tw, th, ov) {
                    let (x, y, w, h) = (xs as u32, ys as u32, (xe - xs) as u32, (ye - ys) as u32);
                    v.push(match img {
                        Img::Byte(i) => Img::Byte(image::imageops::crop_imm(i, x, y, w, h).to_image()),
                        Img::Light(l) => Img::Light(Light { img: image::imageops::crop_imm(&l.img, x, y, w, h).to_image(), gain: l.gain }),
                    });
                    along.extend(mask.as_ref().map(|m| image::imageops::crop_imm(m, x, y, w, h).to_image()));
                }
            }
            out(vec![imgs_out(v), if along.is_empty() { None } else { mask_out(along) }])
        }
        Do::TileMerge => {
            let tiles = need_imgs(0, "图块")?;
            let (w, h, ov) = (u(&p0, "final_width").max(1), u(&p0, "final_height").max(1), u(&p0, "overlap"));
            let (tw, th) = (tiles[0].size().0 as usize, tiles[0].size().1 as usize);
            let per = tile_grid(w, h, tw, th, ov).len().max(1);
            // (a picture's worth of tiles after another's: one picture each)
            let whole = |c: &[Img]| match c.iter().find_map(Img::gain) {
                Some(gain) => Img::Light(merge_tiles(&mut c.iter().map(|t| F { c: 4, d: t.light(gain).img.into_raw(), w: t.size().0 as usize, h: t.size().1 as usize }), w, h, ov).light(gain)),
                None => Img::Byte(merge_tiles(&mut c.iter().map(|t| F::with(&t.clone().look(), 4)), w, h, ov).img()),
            };
            let v = tiles.chunks(per).map(whole).collect();
            // (the tiles' masks, laid as they are)
            let along = match masks_at(ins, 1).filter(|v| !v.is_empty()) {
                Some(m) if m.len() != tiles.len() => return Err(format!("图块有 {} 块，遮罩有 {} 块：要一样多", tiles.len(), m.len())),
                Some(m) => {
                    let m = m.iter().zip(&tiles).map(|(m, t)| matching(m, t.size()).map(|m| F::with(&ops::mask_to_image(&m), 4))).collect::<Result<Vec<_>, _>>()?;
                    mask_out(m.chunks(per).map(|c| red(&merge_tiles(&mut c.iter().cloned(), w, h, ov).img())).collect())
                }
                None => None,
            };
            out(vec![imgs_out(v), along])
        }
        Do::Dedup => {
            let imgs = match ins.first() {
                Some(Some(Data::Image(v))) if !v.is_empty() => v.clone(),
                _ => return Err("少图".into()),
            };
            let thr = num_of(&p0, "similarity_threshold") as f32;
            let hashes: Vec<u64> = imgs.iter().map(|p| ahash(&p.to_rgba())).collect();
            let mut keep: Vec<usize> = Vec::new();
            for i in 0..imgs.len() {
                if !keep.iter().any(|j| 1.0 - (hashes[i] ^ hashes[*j]).count_ones() as f32 / 64.0 >= thr) {
                    keep.push(i);
                }
            }
            // (the masks of those that stay)
            let along = masks_at(ins, 1).filter(|v| !v.is_empty()).map(|m| keep.iter().map(|i| cyc(&m, *i).clone()).collect());
            out(vec![Some(Data::Image(keep.iter().map(|i| imgs[*i].clone()).collect())), along.and_then(mask_out)])
        }
        Do::TextOverlay => {
            let imgs = need_imgs(0, "一张图")?;
            let n = imgs.len().max(nums.len());
            let mut ctx = fluent::TextCtx::new(1.0);
            let mut one = |k: usize| match cyc(&imgs, k) {
                Img::Byte(i) => text_overlay(&mut ctx, i, &nums.params(k)).map(Img::Byte),
                // (written on nothing, and that laid over the light)
                Img::Light(l) => {
                    let (w, h) = l.size();
                    let words = Light::of(&text_overlay(&mut ctx, &RgbaImage::new(w, h), &nums.params(k))?, l.gain);
                    let mut o = l.clone();
                    o.img.pixels_mut().zip(words.img.pixels()).for_each(|(p, q)| p.0 = layer::over_light(p.0, q.0, 1.0, 1.0, 0));
                    Ok(Img::Light(o))
                }
            };
            let v = (0..n).map(&mut one).collect::<Result<Vec<_>, String>>()?;
            out(vec![imgs_out(v)])
        }
        Do::PictureMask => {
            let imgs = need_images(0, "一张图")?;
            let one = |k: usize| {
                let (p, img) = (nums.params(k), cyc(&imgs, k));
                let each = |f: &dyn Fn(&Rgba<u8>) -> u8| GrayImage::from_fn(img.width(), img.height(), |x, y| Luma([f(&img[(x, y)])]));
                Ok(match choice(&p, "channel", MASK_CHANNELS) {
                    0 => each(&|q| (0.299 * f32::from(q[0]) + 0.587 * f32::from(q[1]) + 0.114 * f32::from(q[2])).round() as u8),
                    c @ 1..=4 => each(&|q| q[c - 1]),
                    _ => {
                        let (at, far) = (parse_color(&s(&p, "color"))?, u(&p, "tolerance") as u8 as i32);
                        each(&|q| if (0..3).all(|c| (i32::from(q[c]) - i32::from(at[c])).abs() <= far) { 255 } else { 0 })
                    }
                })
            };
            out(vec![mask_out((0..imgs.len().max(nums.len())).map(one).collect::<Result<_, String>>()?)])
        }
        Do::SolidMask => out(vec![mask_out((0..nums.len().max(1)).map(|k| nums.params(k)).map(|p| ops::solid_mask(num_of(&p, "value").clamp(0.0, 1.0) as f32, u(&p, "width").max(1) as u32, u(&p, "height").max(1) as u32)).collect())]),
        Do::MaskCombine => {
            let (a, b) = (need_masks(0, "遮罩1")?, need_masks(1, "遮罩2")?);
            let one = |k: usize| {
                let p = nums.params(k);
                ops::mask_composite(cyc(&a, k), cyc(&b, k), num_of(&p, "x") as i64, num_of(&p, "y") as i64, ops::MASK_OPS[choice(&p, "operation", MASK_COMBINE)])
            };
            out(vec![mask_out((0..a.len().max(b.len()).max(nums.len())).map(one).collect())])
        }
        Do::MaskAdjust => {
            let masks = need_masks(0, "遮罩")?;
            out(vec![mask_out((0..masks.len().max(nums.len())).map(|k| mask_adjust(cyc(&masks, k), &nums.params(k))).collect())])
        }
        Do::FeatherMask => {
            let masks = need_masks(0, "遮罩")?;
            let v = (0..masks.len().max(nums.len())).map(|k| feather(cyc(&masks, k), &nums.params(k))).collect();
            out(vec![mask_out(v)])
        }
        _ => Err("这个节点不在本机做".into()),
    }
}

/// A mask at another size: bilinear (centre-cropped to the ratio first, `crop`).
pub fn resize_mask(m: &GrayImage, w: u32, h: u32, crop: bool) -> GrayImage {
    if m.dimensions() == (w, h) {
        return m.clone();
    }
    via_rgba(m, |x| ops::scale(x, ops::method("bilinear"), w, h, crop))
}

/// A grey picture as a mask.
pub(self) fn red(img: &RgbaImage) -> GrayImage {
    GrayImage::from_fn(img.width(), img.height(), |x, y| Luma([img[(x, y)][0]]))
}

/// Where a picture is clear, as a mask: white there.
fn clear_of(img: &RgbaImage) -> GrayImage {
    GrayImage::from_fn(img.width(), img.height(), |x, y| Luma([255 - img[(x, y)][3]]))
}

/// A picture as clear as a mask says: where it is white, or (`white` false) where it is black.
fn cleared(img: &mut RgbaImage, m: &GrayImage, white: bool) {
    let m = resize_mask(m, img.width(), img.height(), false);
    for (p, v) in img.pixels_mut().zip(m.pixels()) {
        p[3] = if white { 255 - v[0] } else { v[0] };
    }
}

// ---------------------------------------------------------------- Quantize

/// Image Quantize: a median-cut palette of `colors`, then each pixel its nearest (dithered as `dither`, `DITHERS`).
pub fn quantize(img: &RgbaImage, colors: usize, dither: usize) -> RgbaImage {
    let px: Vec<[u8; 3]> = img.pixels().map(|p| [p[0], p[1], p[2]]).collect();
    let pal = median_cut(&px, colors);
    let near = |c: [f32; 3]| -> usize {
        let mut best = (f32::MAX, 0);
        for (i, q) in pal.iter().enumerate() {
            let d = (0..3).map(|k| (c[k] - q[k] as f32).powi(2)).sum::<f32>();
            if d < best.0 {
                best = (d, i);
            }
        }
        best.1
    };
    let (w, h) = (img.width() as usize, img.height() as usize);
    let mut idx = vec![0usize; w * h];
    match dither {
        1 => {
            let mut buf: Vec<[f32; 3]> = px.iter().map(|c| [c[0] as f32, c[1] as f32, c[2] as f32]).collect();
            for y in 0..h {
                for x in 0..w {
                    let i = y * w + x;
                    let c = buf[i].map(|v| v.clamp(0.0, 255.0));
                    let k = near(c);
                    idx[i] = k;
                    let e = [c[0] - pal[k][0] as f32, c[1] - pal[k][1] as f32, c[2] - pal[k][2] as f32];
                    let mut push = |dx: i64, dy: i64, f: f32| {
                        let (nx, ny) = (x as i64 + dx, y as i64 + dy);
                        if nx >= 0 && (nx as usize) < w && (ny as usize) < h {
                            let j = ny as usize * w + nx as usize;
                            for c in 0..3 {
                                buf[j][c] += e[c] * f;
                            }
                        }
                    };
                    push(1, 0, 7.0 / 16.0);
                    push(-1, 1, 3.0 / 16.0);
                    push(0, 1, 5.0 / 16.0);
                    push(1, 1, 1.0 / 16.0);
                }
            }
        }
        d if d >= 2 => {
            let order = 1usize << (d - 1);
            let m = bayer(order);
            let spread = 2.0 * 256.0 / pal.len().max(1) as f64;
            let mut cache = std::collections::HashMap::new();
            for y in 0..h {
                for x in 0..w {
                    let t = (spread * m[y % order][x % order] + 0.5) as f32;
                    let c = px[y * w + x].map(|v| (v as f32 + t).clamp(0.0, 255.0).trunc());
                    let key = (c[0] as u32) << 16 | (c[1] as u32) << 8 | c[2] as u32;
                    idx[y * w + x] = *cache.entry(key).or_insert_with(|| near(c));
                }
            }
        }
        _ => {
            let mut cache = std::collections::HashMap::new();
            for (i, c) in px.iter().enumerate() {
                let key = (c[0] as u32) << 16 | (c[1] as u32) << 8 | c[2] as u32;
                idx[i] = *cache.entry(key).or_insert_with(|| near(c.map(|v| v as f32)));
            }
        }
    }
    RgbaImage::from_fn(w as u32, h as u32, |x, y| {
        let q = pal[idx[y as usize * w + x as usize]];
        Rgba([q[0], q[1], q[2], img[(x, y)][3]])
    })
}

/// The Bayer matrix of an order (a power of two), as ComfyUI builds it.
fn bayer(order: usize) -> Vec<Vec<f64>> {
    let mut m = vec![vec![0.0]];
    let mut n = 0;
    while m.len() < order {
        n += 1;
        let q = 4f64.powi(n);
        let s = m.len();
        let mut next = vec![vec![0.0; 2 * s]; 2 * s];
        for y in 0..s {
            for x in 0..s {
                let v = q * m[y][x];
                next[y][x] = (v - 1.5) / q;
                next[y][x + s] = (v + 0.5) / q;
                next[y + s][x] = (v + 1.5) / q;
                next[y + s][x + s] = (v - 0.5) / q;
            }
        }
        m = next;
    }
    m
}

/// A palette of at most `n` colours by median cut: the box with the widest channel split at its median, until there are
/// `n` boxes (or no box can be split); each colour the mean of its box.
fn median_cut(px: &[[u8; 3]], n: usize) -> Vec<[u8; 3]> {
    let mut counts = std::collections::HashMap::<[u8; 3], u32>::new();
    for c in px {
        *counts.entry(*c).or_default() += 1;
    }
    let mut colors: Vec<([u8; 3], u32)> = counts.into_iter().collect();
    colors.sort();
    if colors.len() <= n {
        return colors.into_iter().map(|(c, _)| c).collect();
    }
    let mut boxes: Vec<Vec<([u8; 3], u32)>> = vec![colors];
    while boxes.len() < n {
        let range = |b: &Vec<([u8; 3], u32)>| -> (u8, usize) { (0..3).map(|k| (b.iter().map(|c| c.0[k]).max().unwrap_or(0) - b.iter().map(|c| c.0[k]).min().unwrap_or(0), k)).max().unwrap_or((0, 0)) };
        let Some((bi, _)) = boxes.iter().enumerate().filter(|(_, b)| b.len() > 1).max_by_key(|(_, b)| (range(b).0 as u64) * b.iter().map(|c| c.1 as u64).sum::<u64>()) else { break };
        let mut b = boxes.swap_remove(bi);
        let k = range(&b).1;
        b.sort_by_key(|c| c.0[k]);
        let total: u64 = b.iter().map(|c| c.1 as u64).sum();
        let mut acc = 0;
        let mut cut = 1;
        for (i, c) in b.iter().enumerate() {
            acc += c.1 as u64;
            if acc * 2 >= total {
                cut = (i + 1).clamp(1, b.len() - 1);
                break;
            }
        }
        let rest = b.split_off(cut);
        boxes.push(b);
        boxes.push(rest);
    }
    boxes
        .iter()
        .map(|b| {
            let t: f64 = b.iter().map(|c| c.1 as f64).sum();
            std::array::from_fn(|k| (b.iter().map(|c| c.0[k] as f64 * c.1 as f64).sum::<f64>() / t).round() as u8)
        })
        .collect()
}

// ---------------------------------------------------------------- Color Transfer

fn srgb_lin(c: f32) -> f32 {
    if c > 0.04045 { ((c + 0.055) / 1.055).powf(2.4) } else { c / 12.92 }
}

fn lin_srgb(l: f32) -> f32 {
    (if l > 0.003_130_8 { 1.055 * l.max(0.003_130_8).powf(1.0 / 2.4) - 0.055 } else { 12.92 * l }).clamp(0.0, 1.0)
}

/// kornia's rgb_to_lab of a pixel.
fn lab(rgb: [f32; 3]) -> [f32; 3] {
    let [r, g, b] = rgb.map(srgb_lin);
    let x = (0.412453 * r + 0.357580 * g + 0.180423 * b) / 0.95047;
    let y = 0.212671 * r + 0.715160 * g + 0.072169 * b;
    let z = (0.019334 * r + 0.119193 * g + 0.950227 * b) / 1.08883;
    let f = |t: f32| if t > 0.008856 { t.max(0.008856).cbrt() } else { 7.787 * t + 4.0 / 29.0 };
    let (fx, fy, fz) = (f(x), f(y), f(z));
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// kornia's lab_to_rgb of a pixel (clipped).
fn unlab(l: [f32; 3]) -> [f32; 3] {
    let fy = (l[0] + 16.0) / 116.0;
    let fx = l[1] / 500.0 + fy;
    let fz = (fy - l[2] / 200.0).max(0.0);
    let t = |f: f32| if f > 0.206_896_6 { f * f * f } else { (f - 4.0 / 29.0) / 7.787 };
    let (x, y, z) = (t(fx) * 0.95047, t(fy), t(fz) * 1.08883);
    let r = 3.240_481_3 * x - 1.537_151_5 * y - 0.498_536_3 * z;
    let g = -0.969_254_9 * x + 1.875_990_0 * y + 0.041_555_93 * z;
    let b = 0.055_646_64 * x - 0.204_041_34 * y + 1.057_311_1 * z;
    [r, g, b].map(lin_srgb)
}

type M3 = [[f64; 3]; 3];

fn mm(a: &M3, b: &M3) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

fn tr(a: &M3) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| a[j][i]))
}

/// Eigenvalues and eigenvectors (columns) of a symmetric 3 × 3 (Jacobi).
fn eigh(a: &M3) -> ([f64; 3], M3) {
    let mut a = *a;
    let mut v: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..64 {
        let (mut p, mut q, mut big) = (0, 1, 0.0);
        for i in 0..3 {
            for j in i + 1..3 {
                if a[i][j].abs() > big {
                    (p, q, big) = (i, j, a[i][j].abs());
                }
            }
        }
        if big < 1e-15 {
            break;
        }
        let th = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
        let t = th.signum() / (th.abs() + (th * th + 1.0).sqrt());
        let t = if th == 0.0 { 1.0 } else { t };
        let (c, s) = (1.0 / (t * t + 1.0).sqrt(), t / (t * t + 1.0).sqrt());
        let mut r: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        r[p][p] = c;
        r[q][q] = c;
        r[p][q] = s;
        r[q][p] = -s;
        a = mm(&tr(&r), &mm(&a, &r));
        v = mm(&v, &r);
    }
    ([a[0][0], a[1][1], a[2][2]], v)
}

/// The MKL transfer matrix from covariance `cs` to `cr`.
fn mkl(cs: &M3, cr: &M3) -> M3 {
    let eps = 1e-6;
    let (ls, vs) = eigh(cs);
    let ss = ls.map(|l| l.max(0.0).sqrt().max(eps));
    let a: M3 = std::array::from_fn(|i| std::array::from_fn(|j| vs[i][j] * ss[j]));
    let mid = mm(&tr(&a), &mm(cr, &a));
    let (lm, vm) = eigh(&mid);
    let sm = lm.map(|l| l.max(0.0).sqrt());
    let ai: M3 = std::array::from_fn(|i| std::array::from_fn(|j| vs[i][j] / ss[j]));
    let vsm: M3 = std::array::from_fn(|i| std::array::from_fn(|j| vm[i][j] * sm[j]));
    let mh = mm(&vsm, &tr(&vm));
    mm(&ai, &mm(&mh, &tr(&ai)))
}

struct Stats {
    mean: [f64; 3],
    sd: [f64; 3],
    cov: M3,
}

fn frame_stats(x: &[[f32; 3]]) -> Stats {
    let n = x.len().max(1) as f64;
    let mean: [f64; 3] = std::array::from_fn(|k| x.iter().map(|p| p[k] as f64).sum::<f64>() / n);
    let cov: M3 = std::array::from_fn(|i| std::array::from_fn(|j| x.iter().map(|p| (p[i] as f64 - mean[i]) * (p[j] as f64 - mean[j])).sum::<f64>() / n));
    let sd = std::array::from_fn(|k| cov[k][k].sqrt().max(1e-6));
    Stats { mean, sd, cov }
}

fn pool_stats(frames: &[Vec<[f32; 3]>]) -> Stats {
    let n = frames.len().max(1) as f64;
    let mean: [f64; 3] = std::array::from_fn(|k| frames.iter().map(|f| f.iter().map(|p| p[k] as f64).sum::<f64>() / f.len().max(1) as f64).sum::<f64>() / n);
    let cov: M3 = std::array::from_fn(|i| std::array::from_fn(|j| frames.iter().map(|f| f.iter().map(|p| (p[i] as f64 - mean[i]) * (p[j] as f64 - mean[j])).sum::<f64>() / f.len().max(1) as f64).sum::<f64>() / n));
    let sd = std::array::from_fn(|k| cov[k][k].sqrt().max(1e-6));
    Stats { mean, sd, cov }
}

fn rgb_px(img: &RgbaImage) -> Vec<[f32; 3]> {
    img.pixels().map(|p| [p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0]).collect()
}

/// Color Transfer: `method` (`TRANSFERS`), statistics `stats` (`STATS`).
pub fn color_transfer(target: &[RgbaImage], refs: &[RgbaImage], method: usize, stats: usize, target_index: usize, strength: f32) -> Vec<RgbaImage> {
    if strength == 0.0 {
        return target.to_vec();
    }
    let lerp = |a: f32, b: f32| if strength == 1.0 { b } else { a + (b - a) * strength };
    let finish = |img: &RgbaImage, rgb: Vec<[f32; 3]>| {
        RgbaImage::from_fn(img.width(), img.height(), |x, y| {
            let p = rgb[(y * img.width() + x) as usize];
            let u = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
            Rgba([u(p[0]), u(p[1]), u(p[2]), img[(x, y)][3]])
        })
    };
    let ti = target_index.min(target.len() - 1);
    match method {
        // (histogram matching per channel)
        2 => {
            let bins = |v: f32| ((v * 255.0) as i64).clamp(0, 255) as usize;
            let cdf = |frames: &[&RgbaImage]| -> [Vec<f64>; 3] {
                std::array::from_fn(|c| {
                    let mut h = [0f64; 256];
                    for f in frames {
                        for p in f.pixels() {
                            h[bins(p[c] as f32 / 255.0)] += 1.0;
                        }
                    }
                    let mut acc = 0.0;
                    let mut cdf: Vec<f64> = h
                        .iter()
                        .map(|v| {
                            acc += v;
                            acc
                        })
                        .collect();
                    let last = cdf[255].max(1.0);
                    cdf.iter_mut().for_each(|v| *v /= last);
                    cdf
                })
            };
            let lut = |s: &[Vec<f64>; 3], r: &[Vec<f64>; 3]| -> [Vec<f32>; 3] { std::array::from_fn(|c| (0..256).map(|i| (r[c].partition_point(|x| *x < s[c][i]).min(255)) as f32 / 255.0).collect()) };
            let all_r: Vec<&RgbaImage> = refs.iter().collect();
            let all_t: Vec<&RgbaImage> = target.iter().collect();
            let shared = match stats {
                1 => Some(lut(&cdf(&all_t), &cdf(&all_r))),
                2 => Some(lut(&cdf(&[&target[ti]]), &cdf(&all_r))),
                _ => None,
            };
            target
                .iter()
                .enumerate()
                .map(|(i, img)| {
                    let l = shared.clone().unwrap_or_else(|| lut(&cdf(&[img]), &cdf(&[&refs[i.min(refs.len() - 1)]])));
                    let rgb = rgb_px(img).iter().map(|p| std::array::from_fn(|c| lerp(p[c], l[c][bins(p[c])]))).collect();
                    finish(img, rgb)
                })
                .collect()
        }
        3 => target
            .iter()
            .enumerate()
            .map(|(i, img)| {
                let r = &refs[i.min(refs.len() - 1)];
                let r = if r.dimensions() == img.dimensions() { r.clone() } else { ops::scale(r, ops::method("bilinear"), img.width(), img.height(), false) };
                let m = wavelet_reconstruction(&F::with(img, 3), &F::with(&r, 3));
                let src = rgb_px(img);
                let rgb = (0..src.len()).map(|k| std::array::from_fn(|c| lerp(src[k][c], m.d[k * 3 + c]))).collect();
                finish(img, rgb)
            })
            .collect(),
        _ => {
            let labs = |imgs: &[RgbaImage]| imgs.iter().map(|i| rgb_px(i).into_iter().map(lab).collect::<Vec<_>>()).collect::<Vec<_>>();
            let (lt, lr) = (labs(target), labs(refs));
            let reinhard = method == 0;
            let ref_pooled = pool_stats(&lr);
            let shared_src = match stats {
                1 => Some(pool_stats(&lt)),
                2 => Some(frame_stats(&lt[ti])),
                _ => None,
            };
            target
                .iter()
                .enumerate()
                .map(|(i, img)| {
                    let x = &lt[i];
                    let s = shared_src.as_ref().map(|s| Stats { mean: s.mean, sd: s.sd, cov: s.cov }).unwrap_or_else(|| frame_stats(x));
                    let r = if lr.len() == 1 || stats != 0 { Stats { mean: ref_pooled.mean, sd: ref_pooled.sd, cov: ref_pooled.cov } } else { frame_stats(&lr[i.min(lr.len() - 1)]) };
                    let m = if reinhard { None } else { Some(mkl(&s.cov, &r.cov)) };
                    let rgb = x
                        .iter()
                        .map(|p| {
                            let c: [f64; 3] = std::array::from_fn(|k| p[k] as f64 - s.mean[k]);
                            let f: [f64; 3] = match &m {
                                None => std::array::from_fn(|k| c[k] * (r.sd[k] / s.sd[k]) + r.mean[k]),
                                Some(m) => std::array::from_fn(|k| (0..3).map(|j| m[k][j] * c[j]).sum::<f64>() + r.mean[k]),
                            };
                            unlab(std::array::from_fn(|k| lerp(p[k], f[k] as f32)))
                        })
                        .collect();
                    finish(img, rgb)
                })
                .collect()
        }
    }
}

/// SeedVR's wavelet colour fix: the content's detail over the style's low frequencies (5 levels).
fn wavelet_reconstruction(content: &F, style: &F) -> F {
    let decompose = |f: &F| -> (F, F) {
        let mut high = F::new(f.w, f.h, f.c, 0.0);
        let mut img = f.clone();
        for i in 0..5 {
            let low = wavelet_blur(&img, 1 << i);
            for k in 0..high.d.len() {
                high.d[k] += img.d[k] - low.d[k];
            }
            img = low;
        }
        (high, img)
    };
    let (high, _) = decompose(content);
    let (_, low) = decompose(style);
    F { d: high.d.iter().zip(&low.d).map(|(a, b)| a + b).collect(), ..high }
}

fn wavelet_blur(f: &F, radius: usize) -> F {
    let clamp = |i: i64, n: usize| i.clamp(0, n as i64 - 1) as usize;
    let k = [1.0 / 4.0, 1.0 / 2.0, 1.0 / 4.0];
    let mut out = f.clone();
    for (axis, src) in [(0, f.clone()), (1, F::new(0, 0, 0, 0.0))] {
        let src = if axis == 0 { src } else { out.clone() };
        for y in 0..f.h {
            for x in 0..f.w {
                for c in 0..f.c {
                    let mut s = 0.0;
                    for (t, kv) in k.iter().enumerate() {
                        let o = (t as i64 - 1) * radius as i64;
                        s += kv * if axis == 0 { src.at(clamp(x as i64 + o, f.w), y, c) } else { src.at(x, clamp(y as i64 + o, f.h), c) };
                    }
                    out.set(x, y, c, s);
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------- Morphology, Canny

/// A sliding min or max over `n` values `k` wide (from i − k/2 to i + k − 1 − k/2, what is outside left out).
fn slide(v: &[f32], k: usize, max: bool) -> Vec<f32> {
    let n = v.len();
    let before = k / 2;
    let after = k - 1 - before;
    let mut out = vec![0.0; n];
    let mut dq: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
    let better = |a: f32, b: f32| if max { a >= b } else { a <= b };
    let mut next = 0;
    for i in 0..n {
        let hi = (i + after).min(n - 1);
        while next <= hi {
            while dq.back().is_some_and(|&j| better(v[next], v[j])) {
                dq.pop_back();
            }
            dq.push_back(next);
            next += 1;
        }
        let lo = i.saturating_sub(before);
        while dq.front().is_some_and(|&j| j < lo) {
            dq.pop_front();
        }
        out[i] = v[*dq.front().expect("window")];
    }
    out
}

fn morph_plane(p: &[f32], w: usize, h: usize, k: usize, max: bool) -> Vec<f32> {
    let mut rows = vec![0.0; w * h];
    for y in 0..h {
        rows[y * w..(y + 1) * w].copy_from_slice(&slide(&p[y * w..(y + 1) * w], k, max));
    }
    let mut out = vec![0.0; w * h];
    for x in 0..w {
        let col: Vec<f32> = (0..h).map(|y| rows[y * w + x]).collect();
        for (y, v) in slide(&col, k, max).into_iter().enumerate() {
            out[y * w + x] = v;
        }
    }
    out
}

/// Morphology with a flat k × k square (`MORPH_OPS`), every channel.
pub fn morphology(f: &F, op: usize, k: usize) -> F {
    let planes: Vec<Vec<f32>> = (0..f.c)
        .map(|c| {
            let p = f.plane(c);
            let (w, h) = (f.w, f.h);
            let er = |x: &[f32]| morph_plane(x, w, h, k, false);
            let di = |x: &[f32]| morph_plane(x, w, h, k, true);
            match op {
                0 => er(&p),
                1 => di(&p),
                2 => di(&er(&p)),
                3 => er(&di(&p)),
                4 => di(&p).iter().zip(er(&p)).map(|(a, b)| a - b).collect(),
                // bottom hat: closing − x; top hat: x − opening
                5 => er(&di(&p)).iter().zip(&p).map(|(a, b)| a - b).collect(),
                _ => p.iter().zip(di(&er(&p))).map(|(a, b)| a - b).collect(),
            }
        })
        .collect();
    F::from_planes(f.w, f.h, &planes)
}

/// kornia's Canny on the grey of a picture: 0 or 1 a pixel.
pub fn canny(f: &F, low: f32, high: f32) -> Vec<f32> {
    let (w, h) = (f.w, f.h);
    let grey: Vec<f32> = (0..w * h).map(|i| 0.299 * f.d[i * f.c] + 0.587 * f.d[i * f.c + 1] + 0.114 * f.d[i * f.c + 2]).collect();
    let g: Vec<f32> = {
        let raw: Vec<f32> = (-2..=2).map(|x: i32| (-(x * x) as f32 / 2.0).exp()).collect();
        let s: f32 = raw.iter().sum();
        raw.into_iter().map(|v| v / s).collect()
    };
    let blurred = separable(&F { w, h, c: 1, d: grey }, &g, 1, reflect).d;
    let at = |v: &[f32], x: i64, y: i64| v[y.clamp(0, h as i64 - 1) as usize * w + x.clamp(0, w as i64 - 1) as usize];
    let mut mag = vec![0f32; w * h];
    let mut dir = vec![0usize; w * h];
    for y in 0..h as i64 {
        for x in 0..w as i64 {
            let b = |dx: i64, dy: i64| at(&blurred, x + dx, y + dy);
            let gx = -b(-1, -1) + b(1, -1) - 2.0 * b(-1, 0) + 2.0 * b(1, 0) - b(-1, 1) + b(1, 1);
            let gy = -b(-1, -1) - 2.0 * b(0, -1) - b(1, -1) + b(-1, 1) + 2.0 * b(0, 1) + b(1, 1);
            let i = y as usize * w + x as usize;
            mag[i] = (gx * gx + gy * gy + 1e-6).sqrt();
            let ang = (gy.atan2(gx).to_degrees() / 45.0).round_ties_even() * 45.0;
            dir[i] = ((ang / 45.0).rem_euclid(8.0)) as usize % 8;
        }
    }
    const DIRS: [(i64, i64); 8] = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)];
    let nb = |v: &[f32], x: usize, y: usize, k: usize| -> f32 {
        let (dy, dx) = DIRS[k];
        let (nx, ny) = (x as i64 + dx, y as i64 + dy);
        if nx < 0 || ny < 0 || nx >= w as i64 || ny >= h as i64 { 0.0 } else { v[ny as usize * w + nx as usize] }
    };
    let mut edges = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let (pos, neg) = (dir[i], (dir[i] + 4) % 8);
            let m = mag[i];
            let keep = (m - nb(&mag, x, y, pos)).min(m - nb(&mag, x, y, neg)) > 0.0;
            let m = if keep { m } else { 0.0 };
            edges[i] = if m > low { 0.5 } else { 0.0 } + if m > high { 0.5 } else { 0.0 };
        }
    }
    hysteresis(&edges, w, h)
}

/// kornia's hysteresis: weak edges (0.5) next to a strong one (1) become strong, again and again until none does; the
/// strong ones are the answer. Its passes come to the weak edges joined to a strong one through weak ones (8 ways), so
/// that is filled from the strong ones in one go.
fn hysteresis(edges: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut out: Vec<f32> = edges.iter().map(|&e| if e == 1.0 { 1.0 } else { 0.0 }).collect();
    let mut todo: Vec<usize> = (0..w * h).filter(|&i| edges[i] == 1.0).collect();
    while let Some(i) = todo.pop() {
        let (x, y) = ((i % w) as i64, (i / w) as i64);
        for (dy, dx) in [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)] {
            let (nx, ny) = (x + dx, y + dy);
            if nx < 0 || ny < 0 || nx >= w as i64 || ny >= h as i64 {
                continue;
            }
            let j = ny as usize * w + nx as usize;
            if edges[j] == 0.5 && out[j] == 0.0 {
                out[j] = 1.0;
                todo.push(j);
            }
        }
    }
    out
}

// ---------------------------------------------------------------- tiles

/// The tiles of a w × h picture (x0, y0, x1, y1), row by row; the last of a row / column ends at the edge.
pub fn tile_grid(w: usize, h: usize, tw: usize, th: usize, ov: usize) -> Vec<(usize, usize, usize, usize)> {
    let step = |t: usize| ((t as f64 * 0.25).max(t as f64 - ov as f64)).round_ties_even().max(1.0) as usize;
    let (sx, sy) = (step(tw), step(th));
    let mut v = Vec::new();
    let mut y = 0;
    loop {
        let ye = (y + th).min(h);
        let ys = ye.saturating_sub(th);
        let mut x = 0;
        loop {
            let xe = (x + tw).min(w);
            let xs = xe.saturating_sub(tw);
            v.push((xs, ys, xe, ye));
            if xe >= w {
                break;
            }
            x += sx;
        }
        if ye >= h {
            break;
        }
        y += sy;
    }
    v
}

/// Tiles of four channels in one picture, those that lie over each other faded into each other.
fn merge_tiles(tiles: &mut dyn Iterator<Item = F>, w: usize, h: usize, ov: usize) -> F {
    let mut tiles = tiles.peekable();
    let (tw, th) = tiles.peek().map_or((1, 1), |t| (t.w, t.h));
    let coords = tile_grid(w, h, tw, th, ov);
    let ramp = |n: usize| -> Vec<f32> { (0..n).map(|i| if ov > 0 { (std::f32::consts::PI * if n == 1 { 0.0 } else { i as f32 / (n - 1) as f32 }).sin().max(1e-5) } else { 1.0 }).collect() };
    let (wy, wx) = (ramp(th), ramp(tw));
    let mut canvas = vec![0f32; w * h * 4];
    let mut weight = vec![0f32; w * h];
    for (f, (xs, ys, xe, ye)) in tiles.zip(coords) {
        let rh = (ye - ys).min(f.h);
        let rw = (xe - xs).min(f.w);
        for y in 0..rh {
            for x in 0..rw {
                let m = wy[y] * wx[x];
                let i = (ys + y) * w + xs + x;
                for c in 0..4 {
                    canvas[i * 4 + c] += f.at(x, y, c) * m;
                }
                weight[i] += m;
            }
        }
    }
    for (i, wt) in weight.iter().enumerate() {
        let wt = if *wt == 0.0 { 1.0 } else { *wt };
        for c in 0..4 {
            canvas[i * 4 + c] /= wt;
        }
    }
    F { w, h, c: 4, d: canvas }
}

/// Feather Mask: from each side in, the mask times (x + 1) / width for that many pixels.
fn feather(m: &GrayImage, p: &Params) -> GrayImage {
    let (w, h) = (m.width() as usize, m.height() as usize);
    let mut f = mask_f(m);
    let side = |k: &str, n: usize| (num_of(p, k).max(0.0) as usize).min(n);
    let (l, r, t, b) = (side("left", w), side("right", w), side("top", h), side("bottom", h));
    for x in 0..l {
        (0..h).for_each(|y| f[y * w + x] *= (x + 1) as f32 / l as f32);
    }
    for x in 0..r {
        (0..h).for_each(|y| f[y * w + w - 1 - x] *= (x + 1) as f32 / r as f32);
    }
    for y in 0..t {
        (0..w).for_each(|x| f[y * w + x] *= (y + 1) as f32 / t as f32);
    }
    for y in 0..b {
        (0..w).for_each(|x| f[(h - 1 - y) * w + x] *= (y + 1) as f32 / b as f32);
    }
    mask_of(w, h, &f)
}

/// An 8 × 8 average hash (lanczos, Pillow's grey): a bit a pixel brighter than the mean.
fn ahash(img: &RgbaImage) -> u64 {
    let s = ops::scale(img, ops::method("lanczos"), 8, 8, false);
    let l: Vec<u32> = s.pixels().map(|p| (19595 * p[0] as u32 + 38470 * p[1] as u32 + 7471 * p[2] as u32 + 0x8000) >> 16).collect();
    let avg = l.iter().sum::<u32>() as f32 / 64.0;
    l.iter().enumerate().fold(0u64, |acc, (i, v)| if *v as f32 > avg { acc | 1 << i } else { acc })
}

// ---------------------------------------------------------------- HDR, colour spaces

const M709_TO_2020: M3 = [[0.6274038959346991, 0.3292830383778837, 0.0433130656874172], [0.0690972893582320, 0.9195403950754587, 0.0113623155663092], [0.0163914388751503, 0.0880133078772259, 0.8955952532476238]];
const M2020_TO_709: M3 = [[1.6604910021084338, -0.5876411387885494, -0.0728498633198846], [-0.1245504745215905, 1.1328998971259600, -0.0083494226043695], [-0.0181507633549053, -0.1005788980080076, 1.1187296613629125]];
const MACESCG_TO_2020: M3 = [[1.0258247476660107, -0.0200531908382148, -0.0057715568277955], [-0.0022343695199762, 1.0045865018884792, -0.0023521323685036], [-0.0050133514680893, -0.0252900718107852, 1.0303034232788744]];
const M2020_TO_ACESCG: M3 = [[0.9748949779244186, 0.0195991086370050, 0.0055059134385761], [0.0021795627977041, 0.9955354688932213, 0.0022849683090752], [0.0047972396837727, 0.0245320166345895, 0.9706707436816380]];
const LUMA709: [f32; 3] = [0.212_639, 0.715_168_7, 0.072_192_32];
const LUMA2020: [f32; 3] = [0.2627, 0.6780, 0.0593];
const HLG_A: f32 = 0.178_832_77;
const HLG_B: f32 = 0.284_668_92;
const HLG_C: f32 = 0.559_910_7;
const PQ: [f32; 5] = [2610.0 / 16384.0, 2523.0 / 32.0, 3424.0 / 4096.0, 2413.0 / 128.0, 2392.0 / 128.0];
const TINY: f32 = 1.175_494_4e-38;

fn prim(rgb: [f32; 3], m: &M3) -> [f32; 3] {
    std::array::from_fn(|k| (rgb[0] as f64 * m[k][0] + rgb[1] as f64 * m[k][1] + rgb[2] as f64 * m[k][2]) as f32)
}

fn lum(rgb: [f32; 3], w: [f32; 3]) -> f32 {
    rgb[0] * w[0] + rgb[1] * w[1] + rgb[2] * w[2]
}

fn srgb_to_linear(t: f32) -> f32 {
    if t <= 0.04045 { t / 12.92 } else { ((t.max(0.0) + 0.055) / 1.055).powf(2.4) }
}

fn hlg_to_linear(t: f32) -> f32 {
    if t <= 0.5 { t * t / 3.0 } else { (((t.max(0.5) - HLG_C) / HLG_A).exp() + HLG_B) / 12.0 }
}

fn hlg_oetf(v: f32) -> f32 {
    if v <= 1.0 / 12.0 { (3.0 * v.max(0.0)).sqrt() } else { HLG_A * (12.0 * v.max(1.0 / 12.0) - HLG_B).ln() + HLG_C }
}

fn gamut(rgb: [f32; 3], w: [f32; 3]) -> [f32; 3] {
    let l = lum(rgb, w).clamp(0.0, 1.0);
    let (mn, mx) = (rgb[0].min(rgb[1]).min(rgb[2]), rgb[0].max(rgb[1]).max(rgb[2]));
    let up = (1.0 - l) / (mx - l).max(TINY);
    let lo = l / (l - mn).max(TINY);
    let sat = up.min(lo).clamp(0.0, 1.0);
    let inside = mn >= -1e-5 && mx <= 1.00001;
    rgb.map(|c| (if inside { c } else { l + (c - l) * sat }).clamp(0.0, 1.0))
}

/// The tone map of Convert Color Space: the whole picture's brightest decides.
fn tonemap(px: &mut [[f32; 3]], w: [f32; 3]) {
    let peak = px.iter().map(|p| lum(*p, w).max(0.0)).fold(0.0f32, f32::max).max(1.0);
    if peak <= 1.0001 {
        return;
    }
    for p in px.iter_mut() {
        let l = lum(*p, w).max(0.0);
        let s = (1.0 + l / (peak * peak)) / (1.0 + l);
        *p = p.map(|c| c * s);
    }
}

fn pixels3(f: &F) -> Vec<[f32; 3]> {
    (0..f.w * f.h).map(|i| [f.d[i * f.c], f.d[i * f.c + 1], f.d[i * f.c + 2]]).collect()
}

fn with_rgb(f: &F, px: &[[f32; 3]]) -> F {
    let mut o = f.clone();
    for (i, p) in px.iter().enumerate() {
        o.d[i * f.c..i * f.c + 3].copy_from_slice(p);
    }
    o
}

/// Convert Image Color Space: through display-linear Rec.2020 in nits.
pub fn color_space(f: &F, source: &str, dest: &str) -> Result<F, String> {
    if source == dest {
        return Ok(f.clone());
    }
    let mut px = pixels3(f);
    let to = |v: f32| v * 203.0;
    for p in px.iter_mut() {
        *p = match source {
            "sRGB" => prim(p.map(srgb_to_linear), &M709_TO_2020).map(to),
            "线性 sRGB" => prim(*p, &M709_TO_2020).map(to),
            "ACEScg" => prim(*p, &MACESCG_TO_2020).map(to),
            "LogC3" => {
                let lin = p.map(|v| {
                    let v = v.clamp(0.0, 1.0);
                    let l = if v >= 5.367_655 * 0.010_591 + 0.092_809 { (10f32.powf((v - 0.385_537) / 0.247_190) - 0.052_272) / 5.555_556 } else { (v - 0.092_809) / 5.367_655 };
                    l.max(0.0)
                });
                prim(lin, &M709_TO_2020).map(to)
            }
            "ACEScct" => prim(p.map(|v| if v > 0.155_251_14 { (v * 17.52 - 9.72).exp2() } else { (v - 0.072_905_53) / 10.540_238 }), &MACESCG_TO_2020).map(to),
            "Rec.2020 HLG" => {
                let s = p.map(hlg_to_linear);
                let l = lum(s, LUMA2020).max(0.0);
                s.map(|c| c * (l.powf(0.2) * 1000.0))
            }
            "Rec.2020 PQ" => p.map(|v| {
                let q = (v.max(0.0).ln() / PQ[1]).exp_m1();
                ((q + (1.0 - PQ[2])).max(0.0) / ((PQ[3] - PQ[4]) - PQ[4] * q)).powf(1.0 / PQ[0]) * 10000.0
            }),
            s => return Err(format!("不认得色彩空间 {s}")),
        };
    }
    match dest {
        "线性 sRGB" => px.iter_mut().for_each(|p| *p = prim(p.map(|c| c / 203.0), &M2020_TO_709)),
        "ACEScg" => px.iter_mut().for_each(|p| *p = prim(p.map(|c| c / 203.0), &M2020_TO_ACESCG)),
        "LogC3" => px.iter_mut().for_each(|p| {
            let v = prim(p.map(|c| c / 203.0), &M2020_TO_709).map(|c| c.max(0.0));
            *p = v.map(|v| (if v >= 0.010_591 { 0.247_190 * (5.555_556 * v + 0.052_272).log10() + 0.385_537 } else { 5.367_655 * v + 0.092_809 }).clamp(0.0, 1.0));
        }),
        "ACEScct" => px.iter_mut().for_each(|p| {
            let v = prim(p.map(|c| c / 203.0), &M2020_TO_ACESCG);
            *p = v.map(|v| if v > 0.0078125 { (v.max(0.0078125).log2() + 9.72) / 17.52 } else { 10.540_238 * v + 0.072_905_53 });
        }),
        "sRGB" => {
            px.iter_mut().for_each(|p| *p = prim(p.map(|c| c / 203.0), &M2020_TO_709));
            tonemap(&mut px, LUMA709);
            px.iter_mut().for_each(|p| *p = gamut(*p, LUMA709).map(|v| if v <= 0.003_130_8 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 }));
        }
        "Rec.2020 HLG" => {
            px.iter_mut().for_each(|p| *p = p.map(|c| (c / 1000.0).max(0.0)));
            if source == "Rec.2020 PQ" {
                tonemap(&mut px, LUMA2020);
            }
            px.iter_mut().for_each(|p| {
                let l = lum(*p, LUMA2020).max(TINY);
                let mut v = p.map(|c| c * l.powf(1.0 / 1.2 - 1.0));
                if source == "Rec.2020 PQ" {
                    v = gamut(v, LUMA2020);
                }
                *p = v.map(hlg_oetf);
            });
        }
        "Rec.2020 PQ" => px.iter_mut().for_each(|p| {
            *p = p.map(|c| {
                let q = (c.max(0.0) / 10000.0).powf(PQ[0]);
                let q = ((PQ[2] - 1.0) + (PQ[3] - PQ[4]) * q) / (1.0 + PQ[4] * q);
                (q.ln_1p() * PQ[1]).exp()
            })
        }),
        d => return Err(format!("不认得色彩空间 {d}")),
    }
    Ok(with_rgb(f, &px))
}

/// Convert SDR to HDR (Lottes): sRGB in, Rec.2020 HLG out.
pub fn sdr_to_hdr(f: &F, target: f32) -> F {
    let (light, pk) = highlights(f, target);
    let gamma = (1.2 + 0.42 * (pk / 1000.0).log10()) as f32;
    let px: Vec<[f32; 3]> = light
        .into_iter()
        .map(|hdr| {
            let disp = hdr.map(|v| v.max(0.0) * (203.0 / pk as f32));
            let l = lum(disp, LUMA2020);
            disp.map(|v| (v * l.max(1e-12).powf(1.0 / gamma - 1.0)).clamp(0.0, 1.0)).map(|s| if s <= 1.0 / 12.0 { (3.0 * s).sqrt() } else { HLG_A * (12.0 * s - HLG_B).max(1e-12).ln() + HLG_C })
        })
        .collect();
    with_rgb(f, &px)
}

/// The light a picture of 8 bits may have had (Rec.2020, 1 is a white sheet: 203 nits), and the brightest there can be, in nits.
fn highlights(f: &F, target: f32) -> (Vec<[f32; 3]>, f64) {
    const P: [f32; 22] = [
        -0.151_745_65,
        -1.465_687_4,
        -0.266_320_6,
        -1.113_671_8,
        -2.938_028,
        -2.948_824,
        -2.973_761_3,
        -2.978_893_8,
        -2.991_618_4,
        -2.956_256,
        -2.810_376,
        -2.666_443_6,
        -2.584_222_3,
        -2.532_898_2,
        -2.458_465,
        -2.309_132,
        -2.216_365,
        -2.167_824_3,
        -2.096_169,
        -2.062_468_8,
        -2.130_614_5,
        0.5,
    ];
    let t = (target > 0.0).then_some(target);
    let sig = |x: f32| 1.0 / (1.0 + (-x).exp());
    let softplus = |x: f32| (1.0 + x.exp()).ln();
    let (a, d, peak, c) = (0.7 + 0.6 * sig(P[0]), 0.5 + 2.0 * sig(P[1]), 1.0 + 7.0 * sig(P[2]), 0.5 + 2.0 * sig(P[3]));
    let mut knots = [0f32; 17];
    let mut acc = 0.0;
    for (k, kn) in knots.iter_mut().enumerate() {
        acc += softplus(P[4 + k]);
        *kn = acc;
    }
    let blend = P[21].clamp(0.0, 1.0);
    let pk = 1000f64.max(t.unwrap_or(0.0) as f64);
    let px: Vec<[f32; 3]> = pixels3(f)
        .into_iter()
        .map(|p| {
            let rgb = p.map(|v| srgb_to_linear(v.clamp(0.0, 1.0)));
            let y = lum(rgb, [0.2126, 0.7152, 0.0722]);
            let sy = y.max(1e-6);
            let expanded = sy.powf(a) / ((1.0 / peak - c) * sy.powf(a * d) + c).max(1e-5);
            let rgain = (expanded / sy).max(1e-3).log2().clamp(-1.0, 3.5);
            let x = y.clamp(0.0, 1.0).sqrt() * 16.0;
            let i = (x.trunc() as usize).min(15);
            let cgain = knots[i] + (x - i as f32) * (knots[i + 1] - knots[i]);
            let gain = blend * rgain + (1.0 - blend) * cgain;
            let mut hdr = prim(rgb, &M709_TO_2020).map(|v| v * gain.exp2());
            if let Some(t) = t {
                let wg = blend * peak.log2().clamp(-1.0, 3.5) + (1.0 - blend) * knots[16];
                let (sw, tw) = (wg.exp2(), t / 203.0);
                let yh = lum(hdr, LUMA2020);
                let k = (1.0 + (1.0 / tw - 1.0 / sw) * yh).max(1e-6);
                hdr = hdr.map(|v| v / k);
            }
            hdr
        })
        .collect();
    (px, pk)
}

// ---------------------------------------------------------------- Text Overlay

/// The largest of `cov` (`w` x `h`, 0 outside) within a disc of radius `s` (the offsets with dx² + dy² <= s²) around each
/// point of the `w + 2s` x `h + 2s` grid around it. A row of the disc is a span: each width once a sliding max over the
/// rows, then the disc's rows taken together, so s + 1 passes rather than (2s + 1)² reads a point; max is exact, so the
/// values are what reading every offset gives.
fn disc_max(cov: &[f32], w: usize, h: usize, s: usize) -> Vec<f32> {
    let (gw, gh) = (w + 2 * s, h + 2 * s);
    // (padded by 2s: a grid point's disc stays inside)
    let (pw, ph) = (w + 4 * s, h + 4 * s);
    let mut plane = vec![0f32; pw * ph];
    for y in 0..h {
        plane[(y + 2 * s) * pw + 2 * s..][..w].copy_from_slice(&cov[y * w..(y + 1) * w]);
    }
    // the half width of the disc's row dy: the largest dx with dx² + dy² <= s²
    let half = |dy: usize| (0..=s).rev().find(|dx| dx * dx + dy * dy <= s * s).unwrap_or(0);
    let mut out = vec![0f32; gw * gh];
    let mut spans = vec![0f32; pw * ph];
    let mut widths: Vec<usize> = (0..=s).map(half).collect();
    widths.dedup();
    for hw in widths {
        for (row, dst) in plane.chunks_exact(pw).zip(spans.chunks_exact_mut(pw)) {
            dst.copy_from_slice(&slide(row, 2 * hw + 1, true));
        }
        for dy in (0..=s).filter(|&dy| half(dy) == hw) {
            for sy in if dy == 0 { vec![0i64] } else { vec![-(dy as i64), dy as i64] } {
                for gy in 0..gh {
                    // (grid row gy is plane row gy + s; column gx is plane column gx + s)
                    let py = (gy as i64 + s as i64 + sy) as usize;
                    let src = &spans[py * pw + s..][..gw];
                    for (o, v) in out[gy * gw..(gy + 1) * gw].iter_mut().zip(src) {
                        *o = o.max(*v);
                    }
                }
            }
        }
    }
    out
}

/// Add Text: the text wrapped to the picture, shrunk till it fits.
fn text_overlay(ctx: &mut fluent::TextCtx, img: &RgbaImage, p: &Params) -> Result<RgbaImage, String> {
    let text = str_of(p, "text").replace("\\n", "\n").replace("\\t", "\t");
    if text.trim().is_empty() {
        return Ok(img.clone());
    }
    let col = str_of(p, "font_color");
    let rgb = parse_color(if col.trim().is_empty() { "#ffffff" } else { &col })?;
    let outline = p.get("outline").and_then(Value::as_bool).unwrap_or(true);
    let (w, h) = (img.width() as f32, img.height() as f32);
    let margin = (0.01 * w.min(h)).round_ties_even();
    let (max_w, max_h) = ((w - 2.0 * margin).max(1.0), (h - 2.0 * margin).max(1.0));
    let mut size = ((num_of(p, "font_size") as f32 / 100.0 * h).round_ties_even()).max(1.0);
    let floor = size.min((0.02 * h).round_ties_even().max(10.0));
    let ty = |size: f32| fluent::TypeStyle { size, line: size * 1.2, weight: fluent::Weight::Regular, mono: false, italic: false, serif: false };
    let (lines, size) = loop {
        let t = ty(size);
        let width = |ctx: &mut fluent::TextCtx, s: &str| ctx.line(s, &t, fluent::Color::rgb(0xffffff)).width;
        let lines = wrap(ctx, &text, max_w, &width);
        let block = lines.len() as f32 * size * 1.2;
        if block <= max_h || size <= floor {
            break (lines, size);
        }
        size = floor.max((size * 0.9).floor());
    };
    let t = ty(size);
    let stroke = if outline { ((size * 0.04).round_ties_even()).max(1.0) as i32 } else { 0 };
    let pitch = size * 1.2;
    let block = lines.len() as f32 * pitch;
    let top = [margin, (h - block) / 2.0, h - margin - block][choice(p, "position", POSITIONS)];
    let mut out = F::with(img, 4);
    let has_alpha = img.pixels().any(|q| q[3] != 255);
    for (k, line) in lines.iter().enumerate() {
        let Some((px, lw, lh)) = ctx.rasterize_line(line, &t, rgb) else { continue };
        let x0 = match choice(p, "align", ALIGNS) {
            0 => margin,
            1 => (w - lw as f32) / 2.0,
            _ => w - margin - lw as f32,
        };
        let y0 = top + k as f32 * pitch + (pitch - lh as f32) / 2.0;
        // (the outline: the glyphs' coverage grown by the stroke, black under the text)
        let cov = |x: i32, y: i32| if x < 0 || y < 0 || x >= lw as i32 || y >= lh as i32 { 0.0 } else { px[((y as u32 * lw + x as u32) * 4 + 3) as usize] as f32 / 255.0 };
        let lined = if stroke > 0 { disc_max(&px.chunks_exact(4).map(|q| q[3] as f32 / 255.0).collect::<Vec<_>>(), lw as usize, lh as usize, stroke as usize) } else { Vec::new() };
        let gw = lw as i32 + 2 * stroke;
        for y in -stroke..lh as i32 + stroke {
            for x in -stroke..lw as i32 + stroke {
                let (dx, dy) = ((x0 + x as f32).round() as i64, (y0 + y as f32).round() as i64);
                if dx < 0 || dy < 0 || dx >= w as i64 || dy >= h as i64 {
                    continue;
                }
                let a_text = cov(x, y);
                let a_line = if stroke > 0 { lined[((y + stroke) * gw + x + stroke) as usize] } else { 0.0 };
                let a = a_text.max(a_line);
                if a <= 0.0 {
                    continue;
                }
                let fill: [f32; 3] = std::array::from_fn(|c| (rgb[c] as f32 / 255.0) * a_text / a.max(1e-6));
                let (ux, uy) = (dx as usize, dy as usize);
                let da = out.at(ux, uy, 3);
                if has_alpha {
                    let oa = a + (1.0 - a) * da;
                    for c in 0..3 {
                        let v = fill[c] * a + (1.0 - a) * out.at(ux, uy, c) * da;
                        out.set(ux, uy, c, if oa > 1e-5 { v / oa } else { 0.0 });
                    }
                    out.set(ux, uy, 3, oa);
                } else {
                    for c in 0..3 {
                        out.set(ux, uy, c, out.at(ux, uy, c) * (1.0 - a) + fill[c] * a);
                    }
                }
            }
        }
    }
    Ok(out.img())
}

/// ComfyUI's wrap_text: words by width, an over-long word broken by characters.
fn wrap(ctx: &mut fluent::TextCtx, text: &str, max_w: f32, width: &dyn Fn(&mut fluent::TextCtx, &str) -> f32) -> Vec<String> {
    let mut lines = Vec::new();
    for raw in text.split('\n') {
        let words: Vec<&str> = raw.split_whitespace().collect();
        if words.is_empty() {
            lines.push(String::new());
            continue;
        }
        let mut current = String::new();
        for word in words {
            let mut word: String = word.to_owned();
            while width(ctx, &word) > max_w && word.chars().count() > 1 {
                let chars: Vec<char> = word.chars().collect();
                let mut cut = 1;
                while cut < chars.len() && width(ctx, &chars[..cut + 1].iter().collect::<String>()) <= max_w {
                    cut += 1;
                }
                if !current.is_empty() {
                    lines.push(std::mem::take(&mut current));
                }
                lines.push(chars[..cut].iter().collect());
                word = chars[cut..].iter().collect();
            }
            let cand = if current.is_empty() { word.clone() } else { format!("{current} {word}") };
            if current.is_empty() || width(ctx, &cand) <= max_w {
                current = cand;
            } else {
                lines.push(std::mem::replace(&mut current, word));
            }
        }
        if !current.is_empty() {
            lines.push(current);
        }
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    fn img(w: u32, h: u32, f: impl Fn(u32, u32) -> [u8; 4]) -> RgbaImage {
        RgbaImage::from_fn(w, h, |x, y| Rgba(f(x, y)))
    }

    #[test]
    fn numpy_random_state_draws_as_numpy() {
        // (np.random.seed(0); np.random.randint(0, 100, 3) → [44, 47, 64]; np.random.seed(1); permutation(5) → [2, 1, 4, 0, 3])
        let mut r = Mt::new(0);
        assert_eq!([r.randint(100), r.randint(100), r.randint(100)], [44, 47, 64]);
        assert_eq!(Mt::new(1).permutation(5), vec![2, 1, 4, 0, 3]);
    }

    #[test]
    fn tiles_cover_and_merge_back() {
        let t = tile_grid(1000, 600, 512, 512, 128);
        assert_eq!(t, vec![(0, 0, 512, 512), (384, 0, 896, 512), (488, 0, 1000, 512), (0, 88, 512, 600), (384, 88, 896, 600), (488, 88, 1000, 600)]);
        let src = img(300, 200, |x, y| [(x % 256) as u8, (y % 256) as u8, 7, 255]);
        let tiles: Vec<RgbaImage> = tile_grid(300, 200, 128, 128, 32).into_iter().map(|(a, b, c, d)| image::imageops::crop_imm(&src, a as u32, b as u32, (c - a) as u32, (d - b) as u32).to_image()).collect();
        let merged = merge_tiles(&mut tiles.iter().map(|t| F::with(t, 4)), 300, 200, 32).img();
        let diff = merged.pixels().zip(src.pixels()).map(|(a, b)| (0..4).map(|c| (a[c] as i32 - b[c] as i32).abs()).max().unwrap_or(0)).max().unwrap_or(0);
        assert!(diff <= 1, "{diff}");
    }

    #[test]
    fn morphology_windows_as_kornias() {
        let mut f = F::new(7, 5, 3, 0.0);
        f.set(3, 2, 0, 1.0);
        let d = morphology(&f, 1, 3);
        assert_eq!((0..5).flat_map(|y| (0..7).map(move |x| (x, y))).filter(|(x, y)| d.at(*x, *y, 0) == 1.0).count(), 9);
        let e = morphology(&d, 0, 3);
        assert_eq!(e.at(3, 2, 0), 1.0);
        assert_eq!(e.at(2, 2, 0), 0.0);
        // (an even kernel: the window is x − 2 … x + 1, so the pixel at 3 reaches 2 … 5)
        let d2 = morphology(&f, 1, 4);
        assert_eq!((d2.at(1, 2, 0), d2.at(2, 2, 0), d2.at(5, 2, 0), d2.at(6, 2, 0)), (0.0, 1.0, 1.0, 0.0));
    }

    fn noise(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2654435761) | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s >> 8) as f32 / (1u32 << 24) as f32
            })
            .collect()
    }

    #[test]
    fn separable_as_before() {
        fn was(f: &F, taps: &[f32], chans: usize, edge: fn(i64, usize) -> usize) -> F {
            let r = (taps.len() / 2) as i64;
            let (w, h, c) = (f.w, f.h, f.c);
            let mut tmp = vec![0f32; f.d.len()];
            for y in 0..h {
                for x in 0..w {
                    for ch in 0..c {
                        if ch >= chans {
                            tmp[(y * w + x) * c + ch] = f.at(x, y, ch);
                            continue;
                        }
                        let mut s = 0.0;
                        for (k, t) in taps.iter().enumerate() {
                            s += t * f.at(edge(x as i64 + k as i64 - r, w), y, ch);
                        }
                        tmp[(y * w + x) * c + ch] = s;
                    }
                }
            }
            let mut out = F { w, h, c, d: vec![0.0; f.d.len()] };
            for y in 0..h {
                for x in 0..w {
                    for ch in 0..c {
                        let i = (y * w + x) * c + ch;
                        if ch >= chans {
                            out.d[i] = tmp[i];
                            continue;
                        }
                        let mut s = 0.0;
                        for (k, t) in taps.iter().enumerate() {
                            s += t * tmp[(edge(y as i64 + k as i64 - r, h) * w + x) * c + ch];
                        }
                        out.d[i] = s;
                    }
                }
            }
            out
        }
        for (k, (w, h, c, chans, r)) in [(23, 17, 3, 3, 4), (9, 30, 4, 3, 11), (1, 5, 1, 1, 2), (6, 1, 4, 4, 3), (40, 40, 3, 3, 1), (150, 130, 3, 3, 60)].into_iter().enumerate() {
            let f = F { w, h, c, d: noise(w * h * c, k as u32 + 3) };
            let taps: Vec<f32> = (0..2 * r + 1).map(|i| 0.5 + (i as f32 * 0.37 + k as f32).sin().abs()).collect();
            let (a, b) = (separable(&f, &taps, chans, reflect), was(&f, &taps, chans, reflect));
            assert!(a.d.iter().zip(&b.d).all(|(x, y)| x.to_bits() == y.to_bits()), "{w}x{h}x{c} r{r}");
        }
    }

    #[test]
    fn hysteresis_as_before() {
        fn was(mut edges: Vec<f32>, w: usize, h: usize) -> Vec<f32> {
            const DIRS: [(i64, i64); 8] = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)];
            let nb = |v: &[f32], x: usize, y: usize, k: usize| -> f32 {
                let (dy, dx) = DIRS[k];
                let (nx, ny) = (x as i64 + dx, y as i64 + dy);
                if nx < 0 || ny < 0 || nx >= w as i64 || ny >= h as i64 { 0.0 } else { v[ny as usize * w + nx as usize] }
            };
            loop {
                let mut hm = vec![0f32; w * h];
                for y in 0..h {
                    for x in 0..w {
                        let i = y * w + x;
                        let strong_near = (0..8).any(|k| nb(&edges, x, y, k) == 1.0);
                        hm[i] = if edges[i] == 1.0 || (edges[i] == 0.5 && strong_near) { 1.0 } else { 0.0 };
                    }
                }
                let next: Vec<f32> = (0..w * h).map(|i| if hm[i] == 0.0 && edges[i] == 0.5 { 0.5 } else { hm[i] }).collect();
                if next == edges {
                    return hm;
                }
                edges = next;
            }
        }
        for (k, (w, h)) in [(40usize, 30usize), (1, 20), (20, 1), (64, 64)].into_iter().enumerate() {
            for weak in [0.3, 0.6, 0.85] {
                let edges: Vec<f32> = noise(w * h, k as u32 + 11)
                    .into_iter()
                    .map(|v| {
                        if v > 0.97 {
                            1.0
                        } else if v > 1.0 - weak {
                            0.5
                        } else {
                            0.0
                        }
                    })
                    .collect();
                assert_eq!(hysteresis(&edges, w, h), was(edges.clone(), w, h), "{w}x{h} weak {weak}");
            }
        }
    }

    #[test]
    fn disc_max_as_before() {
        for (k, (w, h, s)) in [(17usize, 9usize, 1usize), (30, 12, 3), (5, 5, 6), (1, 1, 2), (40, 20, 7)].into_iter().enumerate() {
            let cov: Vec<f32> = noise(w * h, k as u32 + 5).into_iter().map(|v| if v > 0.8 { v } else { 0.0 }).collect();
            let at = |x: i64, y: i64| if x < 0 || y < 0 || x >= w as i64 || y >= h as i64 { 0.0 } else { cov[y as usize * w + x as usize] };
            let got = disc_max(&cov, w, h, s);
            let si = s as i64;
            for y in -si..h as i64 + si {
                for x in -si..w as i64 + si {
                    let mut want = 0f32;
                    for sy in -si..=si {
                        for sx in -si..=si {
                            if sx * sx + sy * sy <= si * si {
                                want = want.max(at(x + sx, y + sy));
                            }
                        }
                    }
                    assert_eq!(got[((y + si) * (w as i64 + 2 * si) + x + si) as usize].to_bits(), want.to_bits(), "{w}x{h} s{s} at {x},{y}");
                }
            }
        }
    }

    #[test]
    fn canny_finds_a_square_edge() {
        let f = F::of(&img(32, 32, |x, y| if (8..24).contains(&x) && (8..24).contains(&y) { [255, 255, 255, 255] } else { [0, 0, 0, 255] }));
        let e = canny(&f, 0.4, 0.8);
        assert!(e.iter().all(|v| *v == 0.0 || *v == 1.0));
        assert!(e[16 * 32 + 8] == 1.0 || e[16 * 32 + 7] == 1.0);
        assert_eq!(e[16 * 32 + 16], 0.0);
        assert_eq!(e[2 * 32 + 2], 0.0);
    }

    #[test]
    fn color_spaces_round_trip() {
        let f = F::of(&img(8, 1, |x, _| [x as u8 * 30, 128, 255 - x as u8 * 30, 255]));
        for cs in ["线性 sRGB", "ACEScg", "LogC3", "ACEScct", "Rec.2020 PQ"] {
            let there = color_space(&f, "sRGB", cs).unwrap();
            let back = color_space(&there, cs, "sRGB").unwrap();
            let worst = back.d.iter().zip(&f.d).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert!(worst < 0.02, "{cs}: {worst}");
        }
        assert!(sdr_to_hdr(&f, 650.0).d.iter().all(|v| (0.0..=1.0).contains(v)));
    }

    #[test]
    fn quantize_keeps_few_colors_and_transfer_matches_reference() {
        let src = img(16, 16, |x, y| [(x * 16) as u8, (y * 16) as u8, 128, 255]);
        for d in 0..4 {
            let q = quantize(&src, 4, d);
            let colors: std::collections::HashSet<[u8; 4]> = q.pixels().map(|p| p.0).collect();
            assert!(colors.len() <= 4, "{d}: {}", colors.len());
        }
        let target = img(8, 8, |x, _| [x as u8 * 10, 50, 50, 255]);
        let reference = img(8, 8, |x, _| [200, x as u8 * 20, 100, 255]);
        for m in 0..3 {
            let o = color_transfer(&[target.clone()], &[reference.clone()], m, 0, 0, 1.0);
            let mean = |i: &RgbaImage, c: usize| i.pixels().map(|p| p[c] as f32).sum::<f32>() / 64.0;
            assert!((mean(&o[0], 0) - 200.0).abs() < 12.0, "{m}: {}", mean(&o[0], 0));
        }
        assert_eq!(color_transfer(&[target.clone()], &[reference], 0, 0, 0, 0.0)[0], target);
    }

    #[test]
    fn a_blur_and_a_sharpening() {
        let base = img(40, 30, |x, y| if (10..20).contains(&x) && (8..20).contains(&y) { [250, 40, 90, 255] } else { [20, 60, 200, 255] });
        assert_eq!((blur(&base, 0.0), sharpen(&base, 0.0, 1.0), sharpen(&base, 3.0, 0.0)), (base.clone(), base.clone(), base.clone()));
        let flat = RgbaImage::from_pixel(9, 9, Rgba([100, 7, 200, 255]));
        assert_eq!((blur(&flat, 40.0), sharpen(&flat, 3.0, 4.0)), (flat.clone(), flat));
        // (a gaussian of 2 pixels: at an edge half and half, 2 pixels off it 84 to 16)
        let edge = blur(&img(60, 9, |x, _| if x < 30 { [0, 0, 0, 255] } else { [255, 255, 255, 255] }), 2.0);
        assert!((i32::from(edge[(30, 4)][0]) - 153).abs() < 4 && (i32::from(edge[(32, 4)][0]) - 229).abs() < 4, "{} {}", edge[(30, 4)][0], edge[(32, 4)][0]);
        // (past the edge brighter still, before it darker)
        let sharp = sharpen(&img(60, 9, |x, _| if x < 30 { [100, 100, 100, 255] } else { [150, 150, 150, 255] }), 2.0, 1.0);
        assert!(sharp[(29, 4)][0] < 95 && sharp[(30, 4)][0] > 155 && sharp[(5, 4)][0] == 100);
        // (what is clear has no colour to give: a cutout blurs into nothing, not into what is hidden there)
        let cut = img(40, 9, |x, _| if x < 20 { [200, 0, 0, 255] } else { [0, 255, 0, 0] });
        let o = blur(&cut, 3.0);
        assert!(o.pixels().filter(|p| p[3] > 0).all(|p| p[0] > 197 && p[1] < 3), "red to the end");
        assert!((100..150).contains(&o[(20, 4)][3]) && o[(39, 4)][3] == 0);
        let o = sharpen(&cut, 3.0, 2.0);
        assert!(o.pixels().zip(cut.pixels()).all(|(a, b)| a[3] == b[3]) && o[(19, 4)].0 == [200, 0, 0, 255]);
    }

    /// Outputs of one of these nodes, its other values as they come.
    fn run_one(op: Do, v: &[(&str, serde_json::Value)], mut ins: Vec<Option<Data>>) -> Result<Vec<Option<Data>>, String> {
        let d = super::super::def(op);
        ins.resize(d.inputs.len(), None);
        let mut p: Params = d.widgets.iter().map(|w| (w.key().to_owned(), w.default_value())).collect();
        p.extend(v.iter().map(|(k, v)| ((*k).to_owned(), v.clone())));
        let none = std::path::PathBuf::new;
        super::super::local::run_local(op, &p, &ins, Default::default(), &Dirs { outputs: none(), temp: none(), inputs: none(), origin: None }).map(|o| o.outs)
    }

    /// A mask goes with its picture through what changes the frame, and says where what changes the pixels works; one of another size is refused, not stretched.
    #[test]
    fn masks_go_with_their_pictures() {
        let src = img(96, 80, |x, y| [(x * 2) as u8, (y * 3) as u8, 90, 255]);
        let half = GrayImage::from_fn(96, 80, |x, _| Luma([if x < 48 { 255 } else { 0 }]));
        let (pic, mask) = (|| image_out(vec![src.clone()]), || mask_out(vec![half.clone()]));
        // where it is white alone
        for (op, set) in [(Do::GaussBlur, vec![("radius", 6.into())]), (Do::AdjustColor, vec![("invert", true.into())]), (Do::AddNoise, vec![("strength", 0.8.into())]), (Do::Quantize, vec![("colors", 2.into())]), (Do::Unsharp, vec![("strength", 9.into())])] {
            let all = images_at(&run_one(op, &set, vec![pic()]).unwrap(), 0).unwrap().remove(0);
            let part = images_at(&run_one(op, &set, vec![pic(), mask()]).unwrap(), 0).unwrap().remove(0);
            assert!(part.enumerate_pixels().all(|(x, y, p)| p == if x < 48 { &all[(x, y)] } else { &src[(x, y)] }), "{op:?}");
            assert!(run_one(op, &set, vec![pic(), mask_out(vec![GrayImage::new(48, 40)])]).unwrap_err().contains("48 × 40"), "{op:?}");
        }
        // cut into tiles and merged again
        let tiles = [("tile_width", 64.into()), ("tile_height", 64.into()), ("overlap", 16.into())];
        let cut = run_one(Do::TileSplit, &tiles, vec![pic(), mask()]).unwrap();
        let (a, b) = (images_at(&cut, 0).unwrap(), masks_at(&cut, 1).unwrap());
        assert!(a.len() == b.len() && a.len() > 1 && a.iter().zip(&b).all(|(a, b)| a.dimensions() == b.dimensions()));
        let back = run_one(Do::TileMerge, &[("final_width", 96.into()), ("final_height", 80.into()), ("overlap", 16.into())], cut.clone()).unwrap();
        assert!(masks_at(&back, 1).unwrap()[0].pixels().zip(half.pixels()).all(|(a, b)| a[0].abs_diff(b[0]) <= 1));
        assert!(run_one(Do::TileMerge, &tiles, vec![cut[0].clone(), mask_out(vec![b[0].clone()])]).is_err());
        assert!(run_one(Do::TileSplit, &tiles, vec![pic()]).unwrap()[1].is_none());
        // the masks of the pictures that stay
        let o = run_one(Do::Dedup, &[], vec![image_out(vec![src.clone(), src.clone()]), mask_out(vec![half.clone(), GrayImage::new(96, 80)])]).unwrap();
        assert_eq!(masks_at(&o, 1).unwrap(), [half.clone()]);
        // side by side: the second has none
        let mut ins = vec![None; 16];
        (ins[0], ins[1], ins[8]) = (pic(), pic(), mask());
        let o = run_one(Do::StitchImages, &[("spacing", 4.into())], ins).unwrap();
        let (p, m) = (images_at(&o, 0).unwrap().remove(0), masks_at(&o, 1).unwrap().remove(0));
        assert_eq!((p.dimensions(), m.dimensions()), ((196, 80), (196, 80)));
        assert!(m.enumerate_pixels().all(|(x, _, v)| v[0] == if x < 48 { 255 } else { 0 }));
        // (Resize makes the two one size)
        let o = run_one(Do::Resize, &[("width", 32.into()), ("height", 32.into())], vec![pic(), mask_out(vec![GrayImage::new(48, 40)])]).unwrap();
        assert_eq!((images_at(&o, 0).unwrap()[0].dimensions(), masks_at(&o, 1).unwrap()[0].dimensions()), ((32, 32), (32, 32)));
    }

    #[test]
    fn channels_there_and_back() {
        let src = img(16, 9, |x, y| [(x * 16) as u8, (y * 28) as u8, 255 - (x * y) as u8, (x * 9 + y) as u8]);
        for (space, off) in [("RGB", 0), ("YUV", 3)] {
            let v = [("space", space.into())];
            let parts = run_one(Do::ChannelsSplit, &v, vec![image_out(vec![src.clone()])]).unwrap();
            let back = images_at(&run_one(Do::ChannelsMerge, &v, parts.clone()).unwrap(), 0).unwrap();
            let most = back[0].pixels().zip(src.pixels()).flat_map(|(a, b)| (0..4).map(move |c| a[c].abs_diff(b[c]))).max().unwrap();
            assert!(most <= off, "{space}: {most}");
            // (without the transparency: opaque; a plane of another size: brought to the first's)
            let mut three = parts[..3].to_vec();
            three[1] = image_out(vec![RgbaImage::from_pixel(4, 4, Rgba([128, 128, 128, 255]))]);
            let o = images_at(&run_one(Do::ChannelsMerge, &v, three).unwrap(), 0).unwrap();
            assert!(o[0].dimensions() == (16, 9) && o[0].pixels().all(|p| p[3] == 255));
        }
    }

    #[test]
    fn a_mask_makes_clear_and_a_picture_makes_a_mask() {
        let pic = img(4, 1, |x, _| [40 * x as u8, 100, 50, 255]);
        let mask = GrayImage::from_raw(4, 1, vec![0, 100, 200, 255]).unwrap();
        let alpha = |white: &str| images_at(&run_one(Do::JoinAlpha, &[("white", white.into())], vec![image_out(vec![pic.clone()]), mask_out(vec![mask.clone()])]).unwrap(), 0).unwrap()[0].pixels().map(|p| p[3]).collect::<Vec<_>>();
        assert_eq!((alpha("透明"), alpha("不透明")), (vec![255, 155, 55, 0], vec![0, 100, 200, 255]));
        let to = |v: &[(&str, serde_json::Value)]| masks_at(&run_one(Do::PictureMask, v, vec![image_out(vec![pic.clone()])]).unwrap(), 0).unwrap()[0].as_raw().clone();
        let color = |far: i32| to(&[("channel", "颜色".into()), ("color", "#286432".into()), ("tolerance", far.into())]);
        assert_eq!((color(0), color(39), color(40), color(255)), (vec![0, 255, 0, 0], vec![0, 255, 0, 0], vec![255, 255, 255, 0], vec![255; 4]));
        assert_eq!((to(&[("channel", "红".into())]), to(&[("channel", "Alpha".into())])), (vec![0, 40, 80, 120], vec![255; 4]));
        assert!(run_one(Do::PictureMask, &[("channel", "颜色".into()), ("color", "blue".into())], vec![image_out(vec![pic])]).is_err());
    }

    /// Morphology gives back what it was given: a picture for a picture, a mask for a mask.
    #[test]
    fn a_mask_stays_a_mask() {
        let dot = GrayImage::from_fn(7, 7, |x, y| Luma([if x > 2 && x < 5 && y == 3 { 255 } else { 0 }]));
        for (operation, count) in [("膨胀", 12), ("腐蚀", 0), ("形态学梯度", 12), ("顶帽", 2), ("闭运算", 2)] {
            let o = run_one(Do::Morphology, &[("operation", operation.into())], vec![mask_out(vec![dot.clone()])]).unwrap();
            let Some(Data::Mask(v)) = &o[0] else { panic!("{operation}") };
            assert_eq!(v[0].px.iter().filter(|p| **p == 255).count(), count, "{operation}");
        }
        let o = run_one(Do::Morphology, &[("operation", "膨胀".into())], vec![image_out(vec![ops::mask_to_image(&dot)])]).unwrap();
        assert!(matches!(&o[0], Some(Data::Image(_))));
    }

    /// Lists of different lengths: the shorter goes round; what goes along is there for each.
    #[test]
    fn the_shorter_list_goes_round() {
        let (one, two) = (img(20, 10, |x, _| [x as u8 * 10, 0, 0, 255]), img(8, 16, |_, _| [0, 255, 0, 255]));
        let spot = |x0: u32| GrayImage::from_fn(20, 10, |x, y| Luma([if (x0..x0 + 4).contains(&x) && (2..5).contains(&y) { 255 } else { 0 }]));
        // (one picture and a mask for each thing in it: a crop of each)
        let o = run_one(Do::ImageCrop, &[("mode", "遮罩范围".into())], vec![image_out(vec![one.clone()]), mask_out(vec![spot(1), spot(12), spot(6)])]).unwrap();
        let cuts = images_at(&o, 0).unwrap();
        assert_eq!(cuts.iter().map(|c| (c.dimensions(), c[(0, 0)][0])).collect::<Vec<_>>(), [((4, 3), 10), ((4, 3), 120), ((4, 3), 60)]);
        assert!(matches!((&o[2], &o[3]), (Some(Data::Number(x)), Some(Data::Number(y))) if *x == [1.0, 12.0, 6.0] && *y == [2.0; 3]));
        assert!(masks_at(&o, 1).unwrap().iter().all(|m| m.pixels().all(|p| p[0] == 255)));
        assert!(run_one(Do::ImageCrop, &[("mode", "遮罩范围".into())], vec![image_out(vec![one.clone()])]).unwrap_err().contains("要接遮罩"));
        // (a cutout has a range of its own: where it shows)
        let cut = img(20, 10, |x, y| if (3..9).contains(&x) && y > 5 { [9, 9, 9, 200] } else { [0; 4] });
        let o = run_one(Do::ImageCrop, &[("mode", "遮罩范围".into())], vec![image_out(vec![cut])]).unwrap();
        assert_eq!(images_at(&o, 0).unwrap()[0].dimensions(), (6, 4));
        // (put back where it was: the picture as it was)
        let back = run_one(Do::Layer, &[("x", 12.into()), ("y", 2.into())], vec![image_out(vec![one.clone()]), image_out(vec![cuts[1].clone()])]).unwrap();
        assert_eq!(images_at(&back, 0).unwrap()[0], one);
        // (every picture of every wire in one; or one of each wire at a time)
        let ins = || vec![image_out(vec![one.clone(), two.clone()]), image_out(vec![two.clone()])];
        let sizes = |v: &[(&str, serde_json::Value)]| images_at(&run_one(Do::StitchImages, v, ins()).unwrap(), 0).unwrap().iter().map(|i| i.dimensions()).collect::<Vec<_>>();
        assert_eq!(sizes(&[]), [(20 + 5 + 5, 10)]);
        assert_eq!(sizes(&[("whole", false.into())]), [(20 + 5, 10), (8 + 8, 16)]);
        // (a mask in the picture's place comes out as one, resized like a picture)
        let o = run_one(Do::Resize, &[("width", 10.into()), ("height", 0.into())], vec![mask_out(vec![spot(1)]), mask_out(vec![spot(5)])]).unwrap();
        assert_eq!((masks_at(&o, 0).unwrap()[0].dimensions(), masks_at(&o, 1).unwrap()[0].dimensions()), ((10, 5), (10, 5)));
        let o = run_one(Do::ImageSize, &[], vec![mask_out(vec![spot(1), spot(2)])]).unwrap();
        assert!(matches!(&o[2], Some(Data::Number(n)) if *n == [2.0]));
    }

    #[test]
    fn words_at_the_top_in_the_middle_or_at_the_bottom() {
        let ground = img(200, 100, |_, _| [0, 0, 0, 255]);
        let rows = |position: &str| {
            let o = images_at(&run_one(Do::TextOverlay, &[("text", "H".into()), ("font_size", 20.into()), ("position", position.into()), ("outline", false.into())], vec![image_out(vec![ground.clone()])]).unwrap(), 0).unwrap();
            let lit: Vec<u32> = o[0].enumerate_pixels().filter(|(_, _, p)| p[0] > 128).map(|(_, y, _)| y).collect();
            (lit.iter().min().copied().unwrap(), lit.iter().max().copied().unwrap())
        };
        let (top, middle, bottom) = (rows("上"), rows("中间"), rows("下"));
        assert!(top.1 < 30 && bottom.0 > 70 && (i64::from(middle.0 + middle.1) / 2 - 50).abs() < 5, "{top:?} {middle:?} {bottom:?}");
    }
}
