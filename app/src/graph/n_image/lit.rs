//! What the picture nodes do to pictures of light (HDR), where that is not what they do to 8 bits: sums over floats with no upper end. A node
//! that only makes sense from black to white says so and does not cut the light off; what makes something else of a picture (a model, a mask,
//! edges) sees it as it is shown.

use image::{GrayImage, Rgba, Rgba32FImage};
use serde_json::Value;

use super::super::Params;
use super::super::local::num_of;
use super::{F, gauss_px, reflect, resize_mask, separable};
use crate::light::{Light, brightness};

/// What a node says that works in 8 bits.
pub const EIGHT: &str = "这个节点处理不了 HDR 图像：先用「HDR 转 SDR」";

impl F {
    /// Light as floats, as [`F::of`] has 8 bits: three channels where nothing is see-through.
    pub fn lit(l: &Light) -> F {
        let (w, h) = l.size();
        let (w, h) = (w as usize, h as usize);
        if l.opaque() { F { w, h, c: 3, d: l.img.pixels().flat_map(|p| [p[0], p[1], p[2]]).collect() } } else { F { w, h, c: 4, d: l.img.as_raw().clone() } }
    }

    pub fn light(&self, gain: f32) -> Light {
        let img = Rgba32FImage::from_fn(self.w as u32, self.h as u32, |x, y| {
            let p = &self.d[(y as usize * self.w + x as usize) * self.c..][..self.c];
            Rgba(match self.c {
                1 => [p[0], p[0], p[0], 1.0],
                3 => [p[0], p[1], p[2], 1.0],
                _ => [p[0], p[1], p[2], p[3].clamp(0.0, 1.0)],
            })
        });
        Light { img, gain }
    }
}

/// Blurred by a gaussian of `sigma` pixels; a clear pixel's colour is not mixed in.
fn blurred(l: &Light, sigma: f32) -> F {
    let mut f = F::lit(l);
    let clear = f.c == 4;
    if clear {
        f.d.chunks_exact_mut(4).for_each(|p| (0..3).for_each(|k| p[k] *= p[3]));
    }
    let mut f = separable(&f, &gauss_px(sigma), f.c, reflect);
    if clear {
        f.d.chunks_exact_mut(4).for_each(|p| (0..3).for_each(|k| p[k] = if p[3] > 1e-5 { p[k] / p[3] } else { 0.0 }));
    }
    f
}

pub fn blur(l: &Light, sigma: f32) -> Light {
    if sigma <= 0.0 { l.clone() } else { blurred(l, sigma).light(l.gain) }
}

/// An unsharp mask; what it takes from the dark beside a light stops at none.
pub fn sharpen(l: &Light, sigma: f32, amount: f32) -> Light {
    if sigma <= 0.0 || amount == 0.0 {
        return l.clone();
    }
    let b = blurred(l, sigma);
    let mut o = l.clone();
    for (p, v) in o.img.pixels_mut().zip(b.d.chunks_exact(b.c)) {
        if p[3] > 0.0 {
            (0..3).for_each(|c| p[c] = (p[c] + amount * (p[c] - v[c])).max(p[c].min(0.0)));
        }
    }
    o
}

/// Adjust Color: how much light there is, and how much colour it has. (Brightness, contrast and inverting go by where white is.)
pub fn adjust(l: &Light, p: &Params) -> Result<Light, String> {
    let num = |k: &str, d: f64| p.get(k).and_then(Value::as_f64).unwrap_or(d) as f32;
    if num("brightness", 0.0) != 0.0 || num("contrast", 1.0) != 1.0 || p.get("invert").and_then(Value::as_bool).unwrap_or(false) {
        return Err("HDR 图像只能调曝光和饱和度：要调亮度、对比度或反色，先用「HDR 转 SDR」".into());
    }
    let (k, s) = ((num_of(p, "exposure") as f32).exp2(), num("saturation", 1.0));
    let mut o = l.clone();
    if k != 1.0 || s != 1.0 {
        for p in o.img.pixels_mut() {
            let grey = brightness(&p.0);
            (0..3).for_each(|c| p[c] = (k * (grey + (p[c] - grey) * s)).max((k * p[c]).min(0.0)));
        }
    }
    Ok(o)
}

/// One channel as a grey picture.
pub fn channel(l: &Light, c: usize) -> Light {
    Light { img: Rgba32FImage::from_fn(l.img.width(), l.img.height(), |x, y| { let v = l.img[(x, y)][c]; Rgba([v, v, v, 1.0]) }), gain: l.gain }
}

/// Where it is clear, as a mask: white there.
pub fn clear_of(l: &Light) -> GrayImage {
    GrayImage::from_fn(l.img.width(), l.img.height(), |x, y| image::Luma([255 - (l.img[(x, y)][3] * 255.0).round() as u8]))
}

/// As clear as a mask says: where it is white, or (`white` false) where it is black.
pub fn cleared(l: &mut Light, m: &GrayImage, white: bool) {
    let m = resize_mask(m, l.img.width(), l.img.height(), false);
    for (p, v) in l.img.pixels_mut().zip(m.pixels()) {
        p[3] = f32::from(if white { 255 - v[0] } else { v[0] }) / 255.0;
    }
}

#[cfg(test)]
pub mod tests {
    use std::path::PathBuf;

    use image::{Luma, RgbaImage};
    use serde_json::json;

    use super::super::super::local::{self, Dirs, LocalOut, Own};
    use super::super::super::{Data, Do, Px};
    use super::*;
    use crate::light::{self, Img, tests::sunny};

    pub fn dirs() -> Dirs {
        let d = std::env::temp_dir().join(format!("korat-lit-{:x}", fastrand::u64(..)));
        std::fs::create_dir_all(&d).unwrap();
        Dirs { outputs: d.join("out"), temp: d.join("temp"), inputs: d, origin: None }
    }

    pub fn run(op: Do, p: &[(&str, Value)], ins: Vec<Option<Data>>) -> Result<LocalOut, String> {
        run_in(op, p, ins, &dirs())
    }

    pub fn run_in(op: Do, p: &[(&str, Value)], mut ins: Vec<Option<Data>>, d: &Dirs) -> Result<LocalOut, String> {
        let def = super::super::super::def(op);
        let mut all: Params = def.widgets.iter().map(|w| (w.key().to_owned(), w.default_value())).collect();
        for (k, v) in p {
            assert!(def.widget(k).is_some(), "{op:?} has no {k}");
            all.insert((*k).to_owned(), v.clone());
        }
        ins.resize_with(def.inputs.len(), || None);
        local::run_local(op, &all, &ins, Own::default(), d)
    }

    pub fn lit(l: &Light) -> Option<Data> {
        Some(Data::Image(vec![Px::lit(l.clone())]))
    }

    pub fn bytes(i: &RgbaImage) -> Option<Data> {
        Some(Data::Image(vec![Px::rgba(i.clone())]))
    }

    /// Output `k` of what a node made, as pictures of light.
    pub fn lights(o: &LocalOut, k: usize) -> Vec<Light> {
        let Some(Some(Data::Image(v))) = o.outs.get(k) else { panic!("no pictures") };
        v.iter().map(|p| if let Img::Light(l) = p.img() { l } else { panic!("in 8 bits") }).collect()
    }

    fn one(op: Do, p: &[(&str, Value)], ins: Vec<Option<Data>>) -> Light {
        let l = lights(&run(op, p, ins).unwrap(), 0);
        assert_eq!(l.len(), 1);
        l.into_iter().next().unwrap()
    }

    /// The sun stays as bright as it was through every node that keeps a picture what it is, and so does how the picture is shown.
    #[test]
    fn light_goes_through() {
        let l = sunny(64, 32);
        let sun = |l: &Light| l.img.pixels().map(|p| p[0]).fold(0f32, f32::max);
        let i = || lit(&l);
        let half = Some(Data::Mask(vec![Px::gray(GrayImage::from_pixel(64, 32, Luma([255])))]));
        for (op, p, ins) in [
            (Do::ImageCrop, vec![("x", json!(20)), ("y", json!(0)), ("width", json!(30)), ("height", json!(20))], vec![i()]),
            (Do::RotateFlip, vec![("rotate", json!("顺时针 90°")), ("flip", json!("水平"))], vec![i()]),
            (Do::Resize, vec![("width", json!(64)), ("height", json!(64)), ("fit", json!("填充")), ("color", json!("#ffffff"))], vec![i()]),
            (Do::Resize, vec![("width", json!(128)), ("height", json!(0)), ("method", json!("nearest-exact"))], vec![i()]),
            (Do::ExpandCanvas, vec![("left", json!(8)), ("fill", json!("镜像"))], vec![i()]),
            (Do::ExpandCanvas, vec![("top", json!(8)), ("color", json!(""))], vec![i()]),
            (Do::StitchImages, vec![("layout", json!("纵向"))], vec![bytes(&RgbaImage::from_pixel(64, 16, Rgba([255; 4]))), i()]),
            (Do::Layer, vec![("x", json!(1))], vec![i(), bytes(&RgbaImage::from_pixel(8, 8, Rgba([255; 4])))]),
            (Do::AdjustColor, vec![], vec![i(), half.clone()]),
            (Do::GaussBlur, vec![("radius", json!(0))], vec![i()]),
            (Do::Morphology, vec![("operation", json!("膨胀"))], vec![i()]),
            (Do::SplitAlpha, vec![], vec![i()]),
            (Do::JoinAlpha, vec![("white", json!("不透明"))], vec![i(), half.clone()]),
            (Do::TextOverlay, vec![("text", json!("a")), ("position", json!("下"))], vec![i()]),
            (Do::PanoTurn, vec![("yaw", json!(90))], vec![i()]),
        ] {
            let o = one(op, &p, ins);
            assert!((sun(&o) - 5000.0).abs() < 1.0, "{op:?}: {}", sun(&o));
            assert_eq!(o.gain, l.gain, "{op:?}: shown as it was");
        }
        // (a white sheet beside it is 1, and what a filter makes of a sun is no less light)
        assert_eq!(one(Do::Resize, &[("width", json!(64)), ("height", json!(64)), ("fit", json!("填充")), ("color", json!("#ffffff"))], vec![i()]).img[(0, 0)].0, [1.0; 4]);
        let sum = |l: &Light| l.img.pixels().map(|p| f64::from(p[0])).sum::<f64>();
        assert!((sum(&one(Do::GaussBlur, &[("radius", json!(1.5))], vec![i()])) / sum(&l) - 1.0).abs() < 1e-3);
        assert!(one(Do::Unsharp, &[("radius", json!(2)), ("strength", json!(3))], vec![i()]).img.iter().all(|v| *v >= 0.0));
        let up = one(Do::AdjustColor, &[("exposure", json!(1))], vec![i()]);
        assert!((sun(&up) - 10000.0).abs() < 1.0);
        let grey = one(Do::AdjustColor, &[("saturation", json!(0))], vec![i()]);
        assert!(grey.img.pixels().all(|p| (p[0] - p[1]).abs() < 1e-2 * p[0].max(1.0)));
    }

    #[test]
    fn tiles_and_channels_go_back_together() {
        let l = Light::exposed(sunny(200, 160).img);
        let p = [("tile_width", json!(96)), ("tile_height", json!(96)), ("overlap", json!(32))];
        let tiles = run(Do::TileSplit, &p, vec![lit(&l)]).unwrap();
        assert!(lights(&tiles, 0).iter().all(|t| t.gain == l.gain));
        let near = |a: &Light, b: &Light| a.size() == b.size() && a.img.iter().zip(b.img.iter()).all(|(a, b)| (a - b).abs() <= 1e-3 * a.abs().max(1.0));
        let back = one(Do::TileMerge, &[("final_width", json!(200)), ("final_height", json!(160)), ("overlap", json!(32))], vec![tiles.outs[0].clone()]);
        assert!(near(&back, &l));
        let parts = run(Do::ChannelsSplit, &[], vec![lit(&l)]).unwrap();
        assert!(near(&one(Do::ChannelsMerge, &[], parts.outs[..3].to_vec()), &l));
        assert!(run(Do::ChannelsSplit, &[("space", json!("YUV"))], vec![lit(&l)]).is_err());
    }

    /// What goes by black and white says so, and nothing is cut off behind anybody's back.
    #[test]
    fn what_needs_8_bits_says_so() {
        let l = sunny(16, 8);
        for (op, p) in [(Do::AddNoise, vec![]), (Do::Quantize, vec![]), (Do::SdrToHdr, vec![]), (Do::ColorSpace, vec![]), (Do::AdjustColor, vec![("contrast", json!(1.5))]), (Do::AdjustColor, vec![("invert", json!(true))])] {
            assert!(run(op, &p, vec![lit(&l)]).is_err_and(|e| e.contains("HDR")), "{op:?}");
        }
        assert!(run(Do::ColorTransfer, &[], vec![lit(&l), lit(&l)]).is_err());
        let over = |mode: &str| run(Do::Layer, &[("blend_mode", json!(mode))], vec![lit(&l), lit(&l)]);
        assert!(over("滤色").is_err_and(|e| e.contains("滤色")));
        let sum = lights(&over("线性减淡（添加）").unwrap(), 0);
        assert_eq!(sum[0].img[(8, 2)][0], 10000.0);
        assert_eq!(lights(&over("差值").unwrap(), 0)[0].img[(8, 2)].0, [0.0, 0.0, 0.0, 1.0]);
    }

    /// From 8 bits to light and back; and between primaries.
    #[test]
    fn to_light_and_back() {
        let img = RgbaImage::from_fn(32, 8, |x, _| Rgba([(x * 8) as u8, 100, 50, 255]));
        let l = one(Do::SdrToHdr, &[("encoding", json!("线性（32 位浮点）")), ("target_luminance", json!(0))], vec![bytes(&img)]);
        let most = l.img.pixels().map(|p| p[0]).fold(0f32, f32::max);
        assert!(most > 1.2, "highlights over white: {most}");
        let back = |tone: &str, ev: f64| {
            let o = run(Do::HdrToSdr, &[("tone", json!(tone)), ("exposure", json!(ev))], vec![lit(&l)]).unwrap();
            let Some(Some(Data::Image(v))) = o.outs.first().cloned() else { panic!() };
            assert!(v[0].light.is_none());
            v[0].to_rgba()
        };
        assert!(back("自动", 0.0) == l.look(0.0), "as the preview shows it");
        assert!(back("ACES", 1.0)[(16, 4)][0] > back("ACES", 0.0)[(16, 4)][0]);
        let o = run(Do::HdrToSdr, &[("tone", json!("截断"))], vec![bytes(&img)]).unwrap();
        assert!(matches!(&o.outs[0], Some(Data::Image(v)) if v[0].to_rgba() == img), "8 bits are what they were");
        let there = one(Do::ColorSpace, &[("source", json!("线性 sRGB")), ("destination", json!("ACEScg"))], vec![lit(&l)]);
        let again = one(Do::ColorSpace, &[("source", json!("ACEScg")), ("destination", json!("线性 sRGB"))], vec![lit(&there)]);
        assert!(again.img.iter().zip(l.img.iter()).all(|(a, b)| (a - b).abs() < 2e-3), "past white too");
        assert!(matches!(&run(Do::ColorSpace, &[("source", json!("线性 sRGB")), ("destination", json!("Rec.2020 PQ"))], vec![lit(&l)]).unwrap().outs[0], Some(Data::Image(v)) if v[0].light.is_none()));
    }

    /// Loaded, shown and saved: a file of light has all of it at the end.
    #[test]
    fn from_a_file_to_a_file() {
        let d = dirs();
        let l = sunny(64, 32);
        let own = Own { image: Some((std::sync::Arc::new(l.exr(true).unwrap()), None)), ..Own::default() };
        let o = local::run_local(Do::LoadImage, &Params::new(), &[], own, &d).unwrap();
        assert!(lights(&o, 0)[0].img == l.img);
        let read = |p: &PathBuf| light::read(&std::fs::read(p).unwrap()).unwrap().unwrap();
        let shown = run_in(Do::Preview, &[], vec![o.outs[0].clone()], &d).unwrap();
        assert!(matches!(&shown.shown[..], [local::Shown::Picture(_, (64, 32), _, Some(f))] if read(f).img[(32, 8)][0] == 5000.0));
        for (format, depth, whole) in [("exr", "16 位浮点", false), ("exr", "32 位浮点", true), ("hdr", "16 位浮点", false)] {
            let o = run_in(Do::SaveAny, &[("image_format", json!(format)), ("exr_depth", json!(depth))], vec![o.outs[0].clone()], &d).unwrap();
            let [local::Shown::Picture(_, _, _, Some(f))] = &o.shown[..] else { panic!("{format}") };
            assert!(f.extension().unwrap() == format && (read(f).img[(32, 8)][0] - 5000.0).abs() < 20.0 && (read(f).img == l.img) == whole, "{format} {depth}");
        }
        // (a picture of 8 bits: what it shows is what comes back)
        let img = RgbaImage::from_fn(16, 16, |x, y| Rgba([(x * 16) as u8, (y * 16) as u8, 200, 255]));
        let o = run_in(Do::SaveAny, &[("image_format", json!("exr"))], vec![bytes(&img)], &d).unwrap();
        let [local::Shown::Picture(_, _, _, Some(f))] = &o.shown[..] else { panic!() };
        assert!(read(f).toned(light::Tone::Clip, 0.0) == img);
        // (and as a PNG, a picture of light is as it is shown)
        let o = run_in(Do::SaveAny, &[], vec![lit(&l)], &d).unwrap();
        let [local::Shown::Picture(_, _, _, Some(f))] = &o.shown[..] else { panic!() };
        assert!(image::open(f).unwrap().into_rgba8() == l.look(0.0));
        let _ = std::fs::remove_dir_all(&d.inputs);
    }
}
