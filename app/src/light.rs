//! Pictures of light: floats in linear sRGB (Rec. 709's primaries, 1 is a white sheet) with no upper end, as Radiance (.hdr) and OpenEXR files
//! have them. What works on them keeps them so; everything else sees them as they are shown, in 8 bits ([`Light::look`]). How bright that is
//! is worked out once, of the whole picture, and handed on to what is made of it: the parts of a picture look alike, and fit together again.

use std::io::Cursor;

use image::{Rgba, Rgba32FImage, RgbaImage};

use crate::mesh::obj::{linear, screen};
use crate::ops::{self, Method};

/// The most pixels one may have (16 bytes each).
const MOST: u64 = 1 << 27;
/// The most a half float holds.
const HALF: f32 = 65504.0;

#[derive(Clone, Debug)]
pub struct Light {
    /// Its transparency is 0…1, and its colour not dimmed by it.
    pub img: Rgba32FImage,
    /// What its look multiplies it by.
    pub gain: f32,
}

/// A picture as a file has it, or a node: in 8 bits, or of light.
#[derive(Clone, Debug)]
pub enum Img {
    Byte(RgbaImage),
    Light(Light),
}

/// How light becomes a picture of 8 bits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Tone {
    /// As it is shown everywhere: exposed for its own brightness, the highlights rolled off as on film.
    Look,
    Reinhard,
    Aces,
    /// What is over 1 is cut off.
    Clip,
}

/// `f` of each row of `n` of `out`, on all cores where there is much of it.
pub fn rows<T: Send>(out: &mut [T], n: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let n = n.max(1);
    let all = out.len() / n;
    let threads = if cfg!(target_family = "wasm") || out.len() < 1 << 16 { 1 } else { crate::mesh::raster::threads().min(all) };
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

/// How bright a colour is (Rec. 709).
pub fn brightness(p: &[f32]) -> f32 {
    0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]
}

/// A colour of 8 bits as light.
pub fn fill(c: [u8; 4]) -> Rgba<f32> {
    let [r, g, b, a] = c.map(|v| f32::from(v) / 255.0);
    Rgba([linear(r), linear(g), linear(b), a])
}

/// What makes the middle of a picture's light a middle grey.
fn gain_of(img: &Rgba32FImage) -> f32 {
    // (a million points tell as much as all of them)
    let step = (img.len() / 4 / (1 << 20)).max(1) | 1;
    let (mut sum, mut n) = (0f64, 0u32);
    for p in img.as_raw().chunks_exact(4).step_by(step) {
        sum += f64::from((brightness(p).clamp(0.0, 1e6) + 1e-4).ln());
        n += 1;
    }
    0.18 / ((sum / f64::from(n.max(1))).exp() as f32).clamp(1e-3, 1e3)
}

fn byte(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

impl Light {
    /// What a file holds: what is no number is none, what is endless is as much as there can be.
    fn read(mut img: Rgba32FImage) -> Light {
        for v in img.iter_mut().filter(|v| !v.is_finite()) {
            *v = if *v == f32::INFINITY { HALF } else { 0.0 };
        }
        let gain = gain_of(&img);
        Light { img, gain }
    }

    /// A picture of 8 bits as the light it shows.
    pub fn of(img: &RgbaImage, gain: f32) -> Light {
        let table: Vec<f32> = (0..256).map(|i| linear(i as f32 / 255.0)).collect();
        let lit = Rgba32FImage::from_fn(img.width(), img.height(), |x, y| {
            let [r, g, b, a] = img[(x, y)].0;
            Rgba([table[r as usize], table[g as usize], table[b as usize], f32::from(a) / 255.0])
        });
        Light { img: lit, gain }
    }

    /// The same, exposed for its own brightness.
    pub fn exposed(img: Rgba32FImage) -> Light {
        let gain = gain_of(&img);
        Light { img, gain }
    }

    pub fn size(&self) -> (u32, u32) {
        self.img.dimensions()
    }

    pub fn opaque(&self) -> bool {
        self.img.pixels().all(|p| p[3] >= 1.0)
    }

    /// How it is shown, `ev` stops brighter.
    pub fn look(&self, ev: f32) -> RgbaImage {
        self.toned(Tone::Look, ev)
    }

    pub fn toned(&self, tone: Tone, ev: f32) -> RgbaImage {
        let (w, h) = self.size();
        let mut out = vec![0u8; w as usize * h as usize * 4];
        let (n, src) = (w as usize * 4, self.img.as_raw());
        let map = self.shown_as(tone, ev);
        rows(&mut out, n, |y, row| {
            for (o, p) in row.chunks_exact_mut(4).zip(src[y * n..][..n].chunks_exact(4)) {
                o.copy_from_slice(&map([p[0], p[1], p[2], p[3]]));
            }
        });
        RgbaImage::from_raw(w, h, out).unwrap_or_default()
    }

    /// The same of one colour of it.
    pub fn shown_as(&self, tone: Tone, ev: f32) -> impl Fn([f32; 4]) -> [u8; 4] + Sync + use<> {
        let k = ev.exp2() * if tone == Tone::Look { self.gain * 1.6 } else { 1.0 };
        move |p| {
            let v = [p[0], p[1], p[2]].map(|c| c.max(0.0) * k);
            let v = match tone {
                Tone::Look => v.map(|c| 1.0 - (-c).exp()),
                Tone::Reinhard => {
                    let l = 1.0 + brightness(&v);
                    v.map(|c| c / l)
                }
                Tone::Aces => aces(v),
                Tone::Clip => v,
            };
            let [r, g, b] = v.map(|c| byte(screen(c.clamp(0.0, 1.0))));
            [r, g, b, byte(p[3])]
        }
    }
}

/// The curve of ACES's reference display (Stephen Hill's fit of RRT and ODT).
fn aces(v: [f32; 3]) -> [f32; 3] {
    const IN: [[f32; 3]; 3] = [[0.59719, 0.35458, 0.04823], [0.07600, 0.90834, 0.01566], [0.02840, 0.13383, 0.83777]];
    const OUT: [[f32; 3]; 3] = [[1.60475, -0.53108, -0.07367], [-0.10208, 1.10813, -0.00605], [-0.00327, -0.07276, 1.07602]];
    let on = |m: &[[f32; 3]; 3], v: [f32; 3]| -> [f32; 3] { std::array::from_fn(|i| m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2]) };
    on(&OUT, on(&IN, v).map(|c| {
        // (past this the curve is at its end, and squares of it would run out)
        let c = c.min(1e6);
        (c * (c + 0.024_578_6) - 0.000_090_537) / (c * (0.983_729 * c + 0.432_951) + 0.238_081)
    }))
}

impl Img {
    pub fn size(&self) -> (u32, u32) {
        match self {
            Img::Byte(i) => i.dimensions(),
            Img::Light(l) => l.size(),
        }
    }

    /// In 8 bits: as it is shown.
    pub fn look(self) -> RgbaImage {
        match self {
            Img::Byte(i) => i,
            Img::Light(l) => l.look(0.0),
        }
    }

    /// As light: what is in 8 bits by what it shows, to be seen beside something that has `gain`.
    pub fn light(&self, gain: f32) -> Light {
        match self {
            Img::Byte(i) => Light::of(i, gain),
            Img::Light(l) => l.clone(),
        }
    }

    pub fn gain(&self) -> Option<f32> {
        if let Img::Light(l) = self { Some(l.gain) } else { None }
    }
}

// ---------------------------------------------------------------- files

const EXR: [u8; 4] = [0x76, 0x2F, 0x31, 0x01];
/// What an EXR written here calls the gain of its look.
const GAIN: &str = "koratGain";

/// Whether a name is that of a picture of light.
pub fn is_named(path: &std::path::Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("exr") || e.eq_ignore_ascii_case("hdr"))
}

/// Whether these are the bytes of a file of light. (Some of Radiance's begin `#?RGBE`.)
pub fn is(b: &[u8]) -> bool {
    b.starts_with(&EXR) || b.starts_with(b"#?")
}

/// What a file of light holds (none: it is another kind of file).
pub fn read(b: &[u8]) -> Option<Result<Light, String>> {
    if b.starts_with(&EXR) {
        return Some(read_exr(b));
    }
    is(b).then(|| {
        let bad = |e: image::ImageError| format!("HDR 图像读不了：{e}");
        let from = image::codecs::hdr::HdrDecoder::new_nonstrict(Cursor::new(b)).map_err(bad)?;
        let m = from.metadata();
        fits(m.width.into(), m.height.into())?;
        image::DynamicImage::from_decoder(from).map(|i| Light::read(i.into_rgba32f())).map_err(bad)
    })
}

/// Another reader's picture, where it is of light.
pub fn of_dynamic(img: image::DynamicImage) -> Img {
    match img {
        image::DynamicImage::ImageRgb32F(_) | image::DynamicImage::ImageRgba32F(_) => Img::Light(Light::read(img.into_rgba32f())),
        img => Img::Byte(img.into_rgba8()),
    }
}

fn fits(w: u64, h: u64) -> Result<(), String> {
    if w == 0 || h == 0 || w.saturating_mul(h) > MOST { Err(format!("HDR 图像太大：{w} × {h}，最多 {MOST} 像素")) } else { Ok(()) }
}

fn read_exr(b: &[u8]) -> Result<Light, String> {
    use exr::prelude::*;
    let bad = |e: Error| match e {
        Error::NotSupported(_) => "这个 EXR 用的压缩或数据类型读不了（DWAA、DWAB、deep）：另存成 ZIP 或 PIZ 压缩".to_owned(),
        e => format!("EXR 读不了：{e}"),
    };
    // (how large it is, before there is room made for it)
    let meta = exr::meta::MetaData::read_from_buffered(Cursor::new(b), false).map_err(bad)?;
    for h in &meta.headers {
        fits(h.layer_size.width() as u64, h.layer_size.height() as u64)?;
    }
    let img = read().no_deep_data().largest_resolution_level().all_channels().first_valid_layer().all_attributes().from_buffered(Cursor::new(b)).map_err(bad)?;
    let (page, layer) = (img.attributes.display_window, &img.layer_data);
    let (w, h) = (page.size.width(), page.size.height());
    fits(w as u64, h as u64)?;
    let list = &layer.channel_data.list;
    // (`R`, or a layer's: `beauty.R`)
    let of = |names: &[&str]| {
        let last = |c: &AnyChannel<FlatSamples>| c.name.to_string().rsplit('.').next().unwrap_or_default().to_owned();
        names.iter().find_map(|n| list.iter().find(|c| c.name.to_string().eq_ignore_ascii_case(n)).or_else(|| list.iter().find(|c| last(c).eq_ignore_ascii_case(n)))).map(|c| &c.sample_data)
    };
    let grey = of(&["Y", "L", "Z"]).or_else(|| list.first().map(|c| &c.sample_data));
    let colour = [of(&["R", "red"]), of(&["G", "green"]), of(&["B", "blue"])];
    let from = if colour.iter().any(Option::is_some) { colour } else { [grey; 3] };
    let clear = of(&["A", "alpha"]);
    let (lw, lh) = (layer.size.width(), layer.size.height());
    let at = layer.attributes.layer_position - page.position;
    // (what the file has no part of: nothing, seen through where it tells of that)
    let mut out = vec![0f32; w * h * 4];
    if clear.is_none() {
        out.chunks_exact_mut(4).for_each(|p| p[3] = 1.0);
    }
    let sample = |s: Option<&FlatSamples>, i: usize| match s {
        Some(FlatSamples::F16(v)) => v[i].to_f32(),
        Some(FlatSamples::F32(v)) => v[i],
        Some(FlatSamples::U32(v)) => v[i] as f32,
        None => 0.0,
    };
    let to_ours = colours(&img.attributes, &layer.attributes);
    rows(&mut out, w * 4, |y, row| {
        let ly = y as i64 - i64::from(at.y());
        if !(0..lh as i64).contains(&ly) {
            return;
        }
        for (x, p) in row.chunks_exact_mut(4).enumerate() {
            let lx = x as i64 - i64::from(at.x());
            if !(0..lw as i64).contains(&lx) {
                continue;
            }
            let i = ly as usize * lw + lx as usize;
            let a = if clear.is_some() { sample(clear, i) } else { 1.0 };
            // (its colours are dimmed by its transparency, ours are not)
            let by = if a > 0.0 && a < 1.0 { 1.0 / a } else { 1.0 };
            let c = to_ours.on(from.map(|s| sample(s, i) * by));
            p.copy_from_slice(&[c[0], c[1], c[2], a.clamp(0.0, 1.0)]);
        }
    });
    let mut l = Light::read(Rgba32FImage::from_raw(w as u32, h as u32, out).ok_or("EXR 读不了")?);
    // (one that was made here is shown as it was then)
    if let Some(exr::meta::attribute::AttributeValue::F32(gain)) = layer.attributes.other.iter().find(|(k, _)| k.to_string() == GAIN).map(|x| x.1) {
        l.gain = if gain.is_finite() && *gain > 0.0 { gain.clamp(1e-6, 1e6) } else { l.gain };
    }
    Ok(l)
}

type Primaries = [[f64; 2]; 4];
type M3 = [[f64; 3]; 3];
const REC709: Primaries = [[0.64, 0.33], [0.30, 0.60], [0.15, 0.06], [0.3127, 0.3290]];
const REC2020: Primaries = [[0.708, 0.292], [0.170, 0.797], [0.131, 0.046], [0.3127, 0.3290]];
const ACESCG: Primaries = [[0.713, 0.293], [0.165, 0.830], [0.128, 0.044], [0.32168, 0.33767]];
const ACES: Primaries = [[0.7347, 0.2653], [0.0, 1.0], [0.0001, -0.0770], [0.32168, 0.33767]];

/// What makes a file's numbers linear sRGB.
struct Ours {
    /// They are codes (ACEScct), not light.
    log: bool,
    /// (none: they are Rec. 709's already)
    m: Option<[[f32; 3]; 3]>,
}

impl Ours {
    fn on(&self, v: [f32; 3]) -> [f32; 3] {
        let v = if self.log { v.map(|c| if c > 0.155_251_14 { (c * 17.52 - 9.72).exp2() } else { (c - 0.072_905_53) / 10.540_238 }) } else { v };
        self.m.map_or(v, |m| std::array::from_fn(|i| m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2]))
    }
}

/// The colours a file says it has: by its primaries, else by the name some programs write. One that says nothing has Rec. 709's.
fn colours(all: &exr::meta::header::ImageAttributes, layer: &exr::meta::header::LayerAttributes) -> Ours {
    use exr::meta::attribute::AttributeValue as V;
    let other = |name: &str| all.other.iter().chain(&layer.other).find(|(k, _)| k.to_string() == name).map(|x| x.1);
    let space = ["colorSpace", "oiio:ColorSpace"].into_iter().find_map(|n| if let Some(V::Text(t)) = other(n) { Some(t.to_string().to_lowercase()) } else { None }).unwrap_or_default();
    let named = |w: &[&str]| w.iter().any(|w| space.contains(w));
    if named(&["acescct"]) {
        return Ours { log: true, m: Some(between(&ACESCG, &REC709)) };
    }
    let told = all.chromaticities.map(|c| [c.red, c.green, c.blue, c.white].map(|v| [f64::from(v.x()), f64::from(v.y())]));
    let told = told.filter(|p| p.iter().flatten().all(|v| v.is_finite() && (-1.0..=1.5).contains(v)) && p.iter().all(|c| c[1].abs() > 1e-6));
    let p = match told {
        Some(p) => p,
        None if matches!(other("acesImageContainerFlag"), Some(V::I32(1))) || named(&["2065", "ap0"]) => ACES,
        None if named(&["acescg", "ap1"]) => ACESCG,
        None if named(&["2020"]) => REC2020,
        None => REC709,
    };
    let same = p.iter().flatten().zip(REC709.iter().flatten()).all(|(a, b)| (a - b).abs() < 1e-3);
    Ours { log: false, m: (!same).then(|| between(&p, &REC709)) }
}

fn mul(a: &M3, b: &M3) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

fn inv(m: &M3) -> M3 {
    let c = |i: usize, j: usize| {
        let (a, b, x, y) = ((i + 1) % 3, (i + 2) % 3, (j + 1) % 3, (j + 2) % 3);
        m[a][x] * m[b][y] - m[a][y] * m[b][x]
    };
    let det: f64 = (0..3).map(|j| m[0][j] * c(0, j)).sum();
    std::array::from_fn(|i| std::array::from_fn(|j| c(j, i) / det))
}

fn apply(m: &M3, v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| (0..3).map(|k| m[i][k] * v[k]).sum())
}

/// Linear RGB of one set of primaries as another's, by Bradford's adaptation of the white.
fn between(a: &Primaries, b: &Primaries) -> [[f32; 3]; 3] {
    const BRADFORD: M3 = [[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]];
    let xyz = |c: [f64; 2]| [c[0] / c[1], 1.0, (1.0 - c[0] - c[1]) / c[1]];
    let to_xyz = |p: &Primaries| -> M3 {
        let col = [xyz(p[0]), xyz(p[1]), xyz(p[2])];
        let m: M3 = std::array::from_fn(|i| std::array::from_fn(|j| col[j][i]));
        let s = apply(&inv(&m), xyz(p[3]));
        std::array::from_fn(|i| std::array::from_fn(|j| m[i][j] * s[j]))
    };
    let (wa, wb) = (apply(&BRADFORD, xyz(a[3])), apply(&BRADFORD, xyz(b[3])));
    let scale: M3 = std::array::from_fn(|i| std::array::from_fn(|j| if i == j { wb[i] / wa[i] } else { 0.0 }));
    let adapt = mul(&inv(&BRADFORD), &mul(&scale, &BRADFORD));
    mul(&inv(&to_xyz(b)), &mul(&adapt, &to_xyz(a))).map(|r| r.map(|v| v as f32))
}

impl Light {
    /// As an OpenEXR file, packed without loss, in half or whole floats.
    pub fn exr(&self, whole: bool) -> Result<Vec<u8>, String> {
        use exr::prelude::*;
        let (w, h) = self.size();
        let clear = !self.opaque();
        let px = self.img.as_raw();
        let at = |c: usize| {
            let v = px.chunks_exact(4).map(|p| if c < 3 && clear && p[3] > 0.0 { p[c] * p[3] } else { p[c] });
            if whole { FlatSamples::F32(v.collect()) } else { FlatSamples::F16(v.map(|v| f16::from_f32(v.clamp(-HALF, HALF))).collect()) }
        };
        let names = ["R", "G", "B", "A"];
        let list = (0..if clear { 4 } else { 3 }).map(|c| AnyChannel::new(names[c], at(c))).collect();
        let encoding = Encoding { compression: Compression::ZIP16, blocks: Blocks::ScanLines, line_order: LineOrder::Increasing };
        let mut b = Vec::new();
        let mut file = Image::from_encoded_channels((w as usize, h as usize), encoding, AnyChannels::sort(list));
        file.layer_data.attributes.other.insert(Text::from(GAIN), AttributeValue::F32(self.gain));
        file.write().to_buffered(Cursor::new(&mut b)).map_err(|e| format!("没能保存：{e}"))?;
        Ok(b)
    }

    /// As a Radiance file: what is see-through is on black.
    pub fn hdr(&self) -> Result<Vec<u8>, String> {
        let (w, h) = self.size();
        let px: Vec<image::Rgb<f32>> = self.img.pixels().map(|p| image::Rgb([p[0], p[1], p[2]].map(|c| c.max(0.0) * p[3]))).collect();
        let mut b = Vec::new();
        image::codecs::hdr::HdrEncoder::new(&mut b).encode(&px, w as usize, h as usize).map_err(|e| format!("没能保存：{e}"))?;
        Ok(b)
    }
}

// ---------------------------------------------------------------- another size

/// To w × h as [`ops::scale`] does with 8 bits. (The `image` crate's own resize cuts floats off at 1.)
pub fn scale(img: &Rgba32FImage, m: Method, w: u32, h: u32, crop: bool) -> Rgba32FImage {
    if crop {
        let (x, y, cw, ch) = ops::centre_cut(img.dimensions(), (w, h));
        return scale(&image::imageops::crop_imm(img, x, y, cw, ch).to_image(), m, w, h, false);
    }
    let (sw, sh) = (img.width() as usize, img.height() as usize);
    let (dw, dh) = (w.clamp(1, ops::MAX_SIDE) as usize, h.clamp(1, ops::MAX_SIDE) as usize);
    if (sw, sh) == (dw, dh) || sw == 0 || sh == 0 {
        return img.clone();
    }
    let larger = dw >= sw && dh >= sh;
    let m = if m == Method::Area { if larger { Method::Nearest } else { Method::Bilinear } } else { m };
    if m == Method::Nearest {
        let at = |i: u32, from: usize, to: usize| (((f64::from(i) + 0.5) * from as f64 / to as f64) as u32).min(from as u32 - 1);
        return Rgba32FImage::from_fn(dw as u32, dh as u32, |x, y| img[(at(x, sw, dw), at(y, sh, dh))]);
    }
    let clear = img.pixels().any(|p| p[3] < 1.0);
    // (where there is no light below nothing, a filter that overshoots makes none)
    let least = if img.as_raw().chunks_exact(4).any(|p| p[..3].iter().any(|v| *v < 0.0)) { f32::NEG_INFINITY } else { 0.0 };
    let (across, down) = (taps(m, sw, dw), taps(m, sh, dh));
    let src = img.as_raw();
    let mut mid = vec![0f32; dw * sh * 4];
    rows(&mut mid, dw * 4, |y, row| {
        let from = &src[y * sw * 4..][..sw * 4];
        for (o, (at, t)) in row.chunks_exact_mut(4).zip(&across) {
            for (p, t) in from[at * 4..].chunks_exact(4).zip(t) {
                let a = if clear { p[3] } else { 1.0 };
                (0..3).for_each(|c| o[c] += p[c] * a * t);
                o[3] += p[3] * t;
            }
        }
    });
    let mut out = vec![0f32; dw * dh * 4];
    rows(&mut out, dw * 4, |y, row| {
        let (at, t) = &down[y];
        for (k, t) in t.iter().enumerate() {
            for (o, v) in row.iter_mut().zip(&mid[(at + k) * dw * 4..][..dw * 4]) {
                *o += v * t;
            }
        }
        for p in row.chunks_exact_mut(4) {
            let a = if clear { p[3].clamp(0.0, 1.0) } else { 1.0 };
            (0..3).for_each(|c| p[c] = if a > 1e-5 { (p[c] / a).max(least) } else { 0.0 });
            p[3] = a;
        }
    });
    Rgba32FImage::from_raw(dw as u32, dh as u32, out).unwrap_or_default()
}

/// What each of `to` pixels is made of, of `from`: the first of them, how much of each.
fn taps(m: Method, from: usize, to: usize) -> Vec<(usize, Vec<f32>)> {
    let sinc = |x: f32| if x == 0.0 { 1.0 } else { let a = x * std::f32::consts::PI; a.sin() / a };
    let (reach, f): (f32, &dyn Fn(f32) -> f32) = match m {
        Method::Lanczos => (3.0, &|x| if x.abs() < 3.0 { sinc(x) * sinc(x / 3.0) } else { 0.0 }),
        Method::Bicubic => (2.0, &cubic),
        _ => (1.0, &|x| (1.0 - x.abs()).max(0.0)),
    };
    let ratio = from as f32 / to as f32;
    let wide = ratio.max(1.0);
    let one = |i: usize| {
        let c = (i as f32 + 0.5) * ratio;
        let first = ((c - reach * wide).floor().max(0.0) as usize).min(from - 1);
        let end = ((c + reach * wide).ceil() as usize).clamp(first + 1, from);
        let t: Vec<f32> = (first..end).map(|j| f((j as f32 + 0.5 - c) / wide)).collect();
        let sum: f32 = t.iter().sum();
        (first, t.iter().map(|v| v / sum).collect())
    };
    (0..to).map(one).collect()
}

/// Catmull and Rom's.
pub fn cubic(x: f32) -> f32 {
    let x = x.abs();
    if x < 1.0 {
        (1.5 * x - 2.5) * x * x + 1.0
    } else if x < 2.0 {
        ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0
    } else {
        0.0
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// A picture with a sun in it, and shadows.
    pub fn sunny(w: u32, h: u32) -> Light {
        Light::exposed(Rgba32FImage::from_fn(w, h, |x, y| if (x, y) == (w / 2, h / 4) { Rgba([5000.0, 4000.0, 3000.0, 1.0]) } else { Rgba([x as f32 / w as f32, y as f32 / h as f32, 0.02, 1.0]) }))
    }

    fn near(a: &Light, b: &Light, off: f32) -> bool {
        a.size() == b.size() && a.img.iter().zip(b.img.iter()).all(|(a, b)| (a - b).abs() <= off * a.abs().max(0.01))
    }

    #[test]
    fn files_hold_what_was_put_in() {
        let l = sunny(40, 20);
        let back = |b: Vec<u8>| read(&b).unwrap().unwrap();
        assert!(back(l.exr(true).unwrap()).img == l.img, "whole floats lose nothing");
        // (a part of a picture is shown as the whole was, from its file too)
        assert_eq!(back(Light { gain: 0.123, ..l.clone() }.exr(false).unwrap()).gain, 0.123);
        assert!(near(&l, &back(l.exr(false).unwrap()), 1e-3), "halves have 11 bits");
        assert!(near(&back(l.hdr().unwrap()), &back(l.hdr().unwrap()), 0.0));
        let h = back(l.hdr().unwrap());
        assert!(h.img[(20, 5)][0] > 4900.0 && (h.img[(39, 0)][0] - 0.975).abs() < 0.01, "one exponent for all three colours");
        // (transparency: dimmed in the file, not in here)
        let mut clear = l.clone();
        clear.img.pixels_mut().enumerate().for_each(|(i, p)| p[3] = [1.0, 0.5, 0.0][i % 3]);
        assert!(near(&clear, &back(clear.exr(true).unwrap()), 1e-5));
        // (more than a half can hold: as much as it can)
        let much = Light::exposed(Rgba32FImage::from_pixel(2, 2, Rgba([1e9, 1.0, 1.0, 1.0])));
        assert_eq!(back(much.exr(false).unwrap()).img[(0, 0)][0], HALF);
        assert!(read(b"\x89PNG").is_none());
    }

    #[test]
    fn a_broken_file_is_an_error() {
        for whole in [sunny(40, 20).exr(false).unwrap(), sunny(40, 20).hdr().unwrap()] {
            for cut in (12..whole.len()).step_by(7) {
                let _ = read(&whole[..cut]);
            }
            for i in (4..whole.len()).step_by(3) {
                let mut b = whole.clone();
                b[i] ^= 0xFF;
                let _ = read(&b);
            }
        }
        assert!(read(&EXR).unwrap().is_err() && read(b"#?RADIANCE\n").unwrap().is_err());
    }

    /// Another program's primaries become ours, and a part of a picture is where it was.
    #[test]
    fn colours_and_windows_of_an_exr() {
        use exr::prelude::*;
        use exr::prelude::attribute::Chromaticities;
        let file = |c: Option<Chromaticities>, window: Option<IntegerBounds>| {
            let channels = SpecificChannels::rgb(|_: Vec2<usize>| (1.0f32, 0.5f32, 0.25f32));
            let mut img = Image::from_channels((2, 2), channels);
            img.attributes.chromaticities = c;
            if let Some(w) = window {
                img.attributes.display_window = w;
                img.layer_data.attributes.layer_position = Vec2(3, 1);
            }
            let mut b = Vec::new();
            img.write().to_buffered(Cursor::new(&mut b)).unwrap();
            read_exr(&b).unwrap()
        };
        assert_eq!(file(None, None).img[(0, 0)].0, [1.0, 0.5, 0.25, 1.0]);
        let v = |c: [f64; 2]| Vec2(c[0] as f32, c[1] as f32);
        let ap1 = Chromaticities { red: v(ACESCG[0]), green: v(ACESCG[1]), blue: v(ACESCG[2]), white: v(ACESCG[3]) };
        // (the matrix from ACEScg to linear sRGB by Bradford that is in use everywhere: 1.70505 -0.62179 -0.08326, -0.13026 1.14080 -0.01055,
        // -0.02400 -0.12897 1.15297)
        let got = file(Some(ap1), None).img[(1, 1)].0;
        for (a, b) in got.iter().zip([1.373_3, 0.437_5, 0.199_8, 1.0]) {
            assert!((a - b).abs() < 2e-4, "{got:?}");
        }
        let l = file(None, Some(IntegerBounds::new((0, 0), (8, 4))));
        assert_eq!((l.size(), l.img[(2, 1)].0, l.img[(3, 1)].0, l.img[(4, 2)].0, l.img[(5, 2)].0), ((8, 4), [0.0, 0.0, 0.0, 1.0], [1.0, 0.5, 0.25, 1.0], [1.0, 0.5, 0.25, 1.0], [0.0, 0.0, 0.0, 1.0]));
    }

    #[test]
    fn eight_bits_come_back_as_they_were() {
        let img = RgbaImage::from_fn(16, 16, |x, y| Rgba([(y * 16 + x) as u8, 255 - (y * 16 + x) as u8, 7, if x == 3 { 100 } else { 255 }]));
        assert!(Light::of(&img, 1.0).toned(Tone::Clip, 0.0) == img);
        assert!(Img::Byte(img.clone()).look() == img);
    }

    #[test]
    fn tones() {
        let l = Light { img: Rgba32FImage::from_fn(5, 1, |x, _| { let v = [0.0, 0.18, 1.0, 50.0, 1e30][x as usize]; Rgba([v, v, v, 1.0]) }), gain: 1.0 };
        for tone in [Tone::Look, Tone::Reinhard, Tone::Aces, Tone::Clip] {
            let v: Vec<u8> = l.toned(tone, 0.0).pixels().map(|p| p[0]).collect();
            assert!(v[0] == 0 && v.windows(2).all(|w| w[0] <= w[1]) && v[1] > 60 && v[4] == 255, "{tone:?} {v:?}");
            assert!(l.toned(tone, 1.0)[(1, 0)][0] > v[1], "{tone:?}: a stop more is brighter");
        }
        assert_eq!(l.toned(Tone::Clip, 0.0)[(2, 0)][0], 255);
    }

    /// What a picture of 8 bits becomes at another size, light does too; and light over 1 stays.
    #[test]
    fn another_size() {
        let flat = Rgba32FImage::from_pixel(30, 20, Rgba([700.0, 0.5, 0.0, 1.0]));
        for m in [Method::Nearest, Method::Bilinear, Method::Area, Method::Bicubic, Method::Lanczos] {
            for (w, h) in [(7, 5), (60, 41), (30, 3)] {
                let s = scale(&flat, m, w, h, false);
                assert!(s.dimensions() == (w, h) && s.pixels().all(|p| (p[0] - 700.0).abs() < 0.01 && (p[1] - 0.5).abs() < 1e-4 && p[2].abs() < 1e-6 && p[3] == 1.0), "{m:?}");
            }
            let img = RgbaImage::from_fn(24, 16, |x, y| Rgba([(x * 10) as u8, (y * 15) as u8, 90, 255]));
            let raw = Rgba32FImage::from_fn(24, 16, |x, y| Rgba(img[(x, y)].0.map(|v| f32::from(v) / 255.0)));
            for (w, h) in [(11, 9), (50, 30)] {
                let (a, b) = (ops::scale(&img, m, w, h, true), scale(&raw, m, w, h, true));
                assert!(a.iter().zip(b.iter()).all(|(a, b)| (f32::from(*a) - b * 255.0).abs() <= 1.01), "{m:?} {w}");
            }
        }
        // (no light below none beside a sun)
        let s = scale(&sunny(40, 20).img, Method::Lanczos, 100, 50, false);
        assert!(s.iter().all(|v| *v >= 0.0));
    }
}
