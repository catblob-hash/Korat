//! The local nodes' work, off the UI thread (ComfyUI's nodes, by and large). Every node works item by item on its
//! input lists; where two lists meet (Composite's base and overlay, say) the shorter one cycles.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;

use image::{GrayImage, Luma, RgbaImage};
use serde_json::Value;

use super::{Data, FLIPS, MATH_OPS, Op, Params, Px, ROTATIONS, ROUNDINGS, def, wired_number};
use crate::imgops;
use crate::ops;
use crate::pics::{self, Pic};

/// A loader's file: a picture (its bytes, a painted mask), or a video / audio file (where, a hash); Load Image's file name
/// (to say which is missing).
#[derive(Default)]
pub struct Own {
    pub image: Option<(Arc<Vec<u8>>, Option<(u32, u32, Arc<Vec<u8>>)>)>,
    pub media: Option<(PathBuf, u64)>,
    pub file: Option<String>,
}

/// Something an output node shows.
pub enum Shown {
    /// A texture, its size, the PNG (for the viewer), the file it went to.
    Picture(Pic, (u32, u32), Arc<Vec<u8>>, Option<PathBuf>),
    Video(PathBuf),
}

/// What a node made here: its outputs and (an output node) what it shows.
pub struct LocalOut {
    pub outs: Vec<Option<Data>>,
    pub shown: Vec<Shown>,
    pub texts: Vec<String>,
}

pub(super) fn str_of(p: &Params, key: &str) -> String {
    p.get(key).map(crate::form::num_text).unwrap_or_default()
}

pub(super) fn images_at(ins: &[Option<Data>], i: usize) -> Option<Vec<RgbaImage>> {
    match ins.get(i) {
        Some(Some(Data::Image(v))) => Some(v.iter().map(Px::to_rgba).collect()),
        _ => None,
    }
}

pub(super) fn masks_at(ins: &[Option<Data>], i: usize) -> Option<Vec<GrayImage>> {
    match ins.get(i) {
        Some(Some(Data::Mask(v))) => Some(v.iter().map(Px::to_gray).collect()),
        _ => None,
    }
}

pub(super) fn texts_at(ins: &[Option<Data>], i: usize) -> Option<Vec<String>> {
    match ins.get(i) {
        Some(Some(Data::Text(v))) => Some(v.clone()),
        _ => None,
    }
}

pub(super) fn cyc<T>(v: &[T], k: usize) -> &T {
    &v[k % v.len()]
}

pub(super) fn image_out(v: Vec<RgbaImage>) -> Option<Data> {
    Some(Data::Image(v.into_iter().map(Px::rgba).collect()))
}

pub(super) fn mask_out(v: Vec<GrayImage>) -> Option<Data> {
    Some(Data::Mask(v.into_iter().map(Px::gray).collect()))
}

/// A mask the size of a picture.
pub(super) fn fitted(m: &GrayImage, w: u32, h: u32) -> GrayImage {
    if m.dimensions() == (w, h) { m.clone() } else { ops::fit_mask(m, w, h) }
}

/// A mask put through a picture's operation (as the red channel).
pub(super) fn via_rgba(m: &GrayImage, f: impl Fn(&RgbaImage) -> RgbaImage) -> GrayImage {
    let rgba = RgbaImage::from_fn(m.width(), m.height(), |x, y| {
        let v = m[(x, y)][0];
        image::Rgba([v, v, v, 255])
    });
    let out = f(&rgba);
    GrayImage::from_fn(out.width(), out.height(), |x, y| Luma([out[(x, y)][0]]))
}

/// A picture to show on a node: a texture and the PNG.
pub(super) fn picture(img: &RgbaImage, file: Option<PathBuf>, png: Option<Vec<u8>>) -> Shown {
    let (w, h) = img.dimensions();
    let png = png.unwrap_or_else(|| imgops::png_rgba(w, h, img.as_raw()));
    let (pic, natural) = pics::texture_of(&image::DynamicImage::ImageRgba8(img.clone()), pics::FULL);
    Shown::Picture(pic, natural, Arc::new(png), file)
}

/// Where a run's files go: Save's (`outputs/`) and what is only shown (`temp/`).
pub struct Dirs {
    pub outputs: PathBuf,
    pub temp: PathBuf,
    pub inputs: PathBuf,
}

/// The numbers and texts wired into a node's widgets: lists, as everything that flows. Item `k` of a run takes the
/// `k`-th of each (the shorter ones cycle).
pub(super) struct Nums<'a> {
    p: &'a Params,
    wired: Vec<(&'static str, Vec<Value>)>,
}

impl<'a> Nums<'a> {
    fn of(op: Op, p: &'a Params, ins: &[Option<Data>]) -> Result<Nums<'a>, String> {
        let d = def(op);
        let mut wired = Vec::new();
        for (i, s) in d.inputs.iter().enumerate() {
            let Some(key) = s.widget else { continue };
            let Some(w) = d.widgets.iter().find(|w| w.key() == key) else { continue };
            match ins.get(i) {
                Some(Some(Data::Number(v))) => wired.push((key, v.iter().map(|x| wired_number(w, *x).map(|x| serde_json::json!(x))).collect::<Result<Vec<_>, _>>()?)),
                Some(Some(Data::Text(v))) if s.socket => {
                    // (a choice wired in: one of the widget's)
                    if let super::W::Combo { src: super::Src::Fixed(choices), .. } = w
                        && let Some(bad) = v.iter().find(|t| !choices.contains(&t.as_str()))
                    {
                        return Err(format!("「{}」没有「{bad}」这一项", w.label()));
                    }
                    wired.push((key, v.iter().map(|t| Value::String(t.clone())).collect()))
                }
                Some(Some(Data::Bool(v))) if s.socket => wired.push((key, v.iter().map(|b| Value::Bool(*b)).collect())),
                _ => {}
            }
        }
        Ok(Nums { p, wired })
    }

    /// How many items the numbers make (0: none is wired).
    pub(super) fn len(&self) -> usize {
        self.wired.iter().map(|(_, v)| v.len()).max().unwrap_or(0)
    }

    /// The widgets' values for item `k`.
    pub(super) fn params(&self, k: usize) -> Params {
        let mut p = self.p.clone();
        for (key, v) in &self.wired {
            if !v.is_empty() {
                p.insert((*key).to_owned(), cyc(v, k).clone());
            }
        }
        p
    }
}

pub(super) fn num_of(p: &Params, k: &str) -> f64 {
    p.get(k).and_then(Value::as_f64).unwrap_or(0.0)
}

pub fn run_local(op: Op, p: &Params, ins: &[Option<Data>], own: Own, dirs: &Dirs) -> Result<LocalOut, String> {
    let nums = Nums::of(op, p, ins)?;
    let p = &nums.params(0);
    let num = |k: &str| num_of(p, k);
    let u = |k: &str| num(k).max(0.0) as u32;
    let s = |k: &str| str_of(p, k);
    let flag = |k: &str| p.get(k).and_then(Value::as_bool).unwrap_or(false);
    let need_images = |i: usize, what: &str| images_at(ins, i).filter(|v| !v.is_empty()).ok_or_else(|| format!("少{what}"));
    let need_masks = |i: usize, what: &str| masks_at(ins, i).filter(|v| !v.is_empty()).ok_or_else(|| format!("少{what}"));
    let outs = match op {
        Op::LoadImage => {
            let Some((bytes, painted)) = own.image else {
                return Err(match own.file.filter(|f| !f.is_empty()) {
                    Some(f) => format!("读不了 {f}（不在输入文件夹里了？）"),
                    None => "还没有图：点上传，或把图片拖进来、⌘V".into(),
                });
            };
            let img = image::load_from_memory(&bytes).map_err(|e| format!("读不了这张图：{e}"))?.to_rgba8();
            let (w, h) = img.dimensions();
            let m = match painted.and_then(|(mw, mh, px)| GrayImage::from_raw(mw, mh, px.to_vec())) {
                Some(m) => fitted(&m, w, h),
                // (as ComfyUI: where the picture is see-through is masked)
                None => GrayImage::from_fn(w, h, |x, y| Luma([255 - img.get_pixel(x, y)[3]])),
            };
            vec![image_out(vec![img]), mask_out(vec![m])]
        }
        Op::LoadVideo | Op::LoadAudio => {
            let Some((path, hash)) = own.media else {
                return Err("还没有文件：点上传，或拖进来".into());
            };
            if !path.exists() {
                return Err(format!("找不到 {}", path.display()));
            }
            vec![Some(if op == Op::LoadVideo { Data::Video(vec![(path, hash)]) } else { Data::Audio(vec![(path, hash)]) })]
        }
        Op::Preview => {
            // (one input of any kind: shown as what it is)
            let slots = match ins.first().cloned().flatten() {
                Some(d @ Data::Image(_)) => vec![Some(d), None, None, None],
                Some(d @ Data::Mask(_)) => vec![None, Some(d), None, None],
                Some(d @ (Data::Video(_) | Data::Audio(_))) => vec![None, None, Some(d), None],
                Some(d @ Data::Text(_)) => vec![None, None, None, Some(d)],
                Some(d @ (Data::Number(_) | Data::Bool(_))) => vec![None, None, None, Some(Data::Text(d.words()))],
                Some(other) => return Err(format!("{}看不了：接图、遮罩、视频、音频或文本", other.ty().name())),
                None => return Err("什么都没接进来".into()),
            };
            return output(None, &slots, dirs);
        }
        Op::Save => {
            let prefix = s("prefix");
            // (the inputs are Image, Video, Text; output's are Image, Mask, Video, Text)
            let ins: Vec<Option<Data>> = vec![ins.first().cloned().flatten(), None, ins.get(1).cloned().flatten(), ins.get(2).cloned().flatten()];
            return output(Some(if prefix.trim().is_empty() { "Korat".to_owned() } else { prefix }), &ins, dirs);
        }
        Op::Scale | Op::ScaleBy | Op::ScalePixels | Op::ScaleSide | Op::Crop | Op::Pad => {
            let imgs = need_images(0, "一张图")?;
            let masks = masks_at(ins, 1).filter(|v| !v.is_empty());
            let m = ops::method(&s("method"));
            let mut out_i = Vec::new();
            let mut out_m = Vec::new();
            for k in 0..imgs.len().max(nums.len()) {
                let img = cyc(&imgs, k);
                let pk = nums.params(k);
                let num = |key: &str| num_of(&pk, key);
                let u = |key: &str| num(key).max(0.0) as u32;
                let (w, h) = img.dimensions();
                let mask = masks.as_ref().map(|v| fitted(cyc(v, k), w, h));
                let resize = |x: &RgbaImage| -> RgbaImage {
                    match op {
                        Op::ScaleBy => ops::scale_by(x, m, num("scale_by") as f32),
                        Op::ScalePixels => ops::scale_to_pixels(x, m, num("megapixels") as f32),
                        Op::ScaleSide => ops::scale_by(x, m, num("side").max(1.0) as f32 / x.width().max(x.height()).max(1) as f32),
                        _ => ops::scale(x, m, u("width"), u("height"), flag("crop")),
                    }
                };
                match op {
                    Op::Crop => {
                        out_i.push(ops::crop(img, u("width").max(1), u("height").max(1), u("x"), u("y")));
                        let mm = mask.unwrap_or_else(|| GrayImage::new(w, h));
                        out_m.push(ops::crop_mask(&mm, u("x"), u("y"), u("width").max(1), u("height").max(1)));
                    }
                    Op::Pad => {
                        let (padded, pad_mask) = ops::pad_for_outpaint(img, u("left"), u("top"), u("right"), u("bottom"), u("feathering"));
                        let mut mm = pad_mask;
                        if let Some(old) = mask {
                            let (l, t) = (u("left").min(ops::MAX_SIDE), u("top").min(ops::MAX_SIDE));
                            for (x, y, v) in old.enumerate_pixels() {
                                let q = mm.get_pixel_mut(x + l, y + t);
                                q[0] = q[0].max(v[0]);
                            }
                        }
                        out_i.push(padded);
                        out_m.push(mm);
                    }
                    _ => {
                        let r = resize(img);
                        let (rw, rh) = r.dimensions();
                        out_m.push(match mask {
                            // (nearest stays a hard mask; the others soften it as they do the picture)
                            Some(mm) => fitted(&via_rgba(&mm, resize), rw, rh),
                            None => GrayImage::new(rw, rh),
                        });
                        out_i.push(r);
                    }
                }
            }
            vec![image_out(out_i), mask_out(out_m)]
        }
        Op::Adjust => {
            let imgs = need_images(0, "一张图")?;
            vec![image_out((0..imgs.len().max(nums.len())).map(|k| adjust(cyc(&imgs, k), &nums.params(k))).collect())]
        }
        Op::Blend | Op::Composite => {
            let base = need_images(0, "底图")?;
            let top = need_images(1, "上层")?;
            let masks = masks_at(ins, 2).filter(|v| !v.is_empty());
            let n = base.len().max(top.len()).max(masks.as_ref().map(Vec::len).unwrap_or(0)).max(nums.len());
            let out = (0..n)
                .map(|k| {
                    let pk = nums.params(k);
                    let num = |key: &str| num_of(&pk, key);
                    let (a, b) = (cyc(&base, k), cyc(&top, k));
                    if op == Op::Composite {
                        return ops::composite(a, b, num("x") as i64, num("y") as i64, flag("resize_source"), masks.as_ref().map(|v| cyc(v, k)));
                    }
                    let mixed = ops::blend(a, b, num("factor") as f32, &s("blend_mode"));
                    match masks.as_ref() {
                        // (a mask limits the blend to where it is white)
                        Some(v) => {
                            let m = fitted(cyc(v, k), a.width(), a.height());
                            RgbaImage::from_fn(a.width(), a.height(), |x, y| {
                                let t = m[(x, y)][0] as f32 / 255.0;
                                let (pa, pb) = (a[(x, y)], mixed[(x, y)]);
                                image::Rgba(std::array::from_fn(|c| (pa[c] as f32 * (1.0 - t) + pb[c] as f32 * t).round() as u8))
                            })
                        }
                        None => mixed,
                    }
                })
                .collect();
            vec![image_out(out)]
        }
        Op::ImageToMask => {
            let imgs = need_images(0, "一张图")?;
            let channel = super::MASK_CHANNELS.iter().position(|c| *c == s("channel")).unwrap_or(0);
            let out = imgs
                .iter()
                .map(|img| match channel {
                    0 => GrayImage::from_fn(img.width(), img.height(), |x, y| {
                        let q = img[(x, y)];
                        Luma([(0.299 * q[0] as f32 + 0.587 * q[1] as f32 + 0.114 * q[2] as f32).round() as u8])
                    }),
                    c => ops::image_to_mask(img, ops::CHANNELS[(c - 1).min(3)]),
                })
                .collect();
            vec![mask_out(out)]
        }
        Op::SolidMask => {
            let one = |pk: &Params| ops::solid_mask(num_of(pk, "value").clamp(0.0, 1.0) as f32, (num_of(pk, "width").max(1.0)) as u32, (num_of(pk, "height").max(1.0)) as u32);
            vec![mask_out((0..nums.len().max(1)).map(|k| one(&nums.params(k))).collect())]
        }
        Op::MaskCombine => {
            let dest = need_masks(0, "遮罩")?;
            let src = need_masks(1, "遮罩2")?;
            let operation = ops::MASK_OPS[super::MASK_COMBINE.iter().position(|c| *c == s("operation")).unwrap_or(0)];
            let n = dest.len().max(src.len()).max(nums.len());
            vec![mask_out(
                (0..n)
                    .map(|k| {
                        let pk = nums.params(k);
                        ops::mask_composite(cyc(&dest, k), cyc(&src, k), num_of(&pk, "x") as i64, num_of(&pk, "y") as i64, operation)
                    })
                    .collect(),
            )]
        }
        Op::MaskAdjust => {
            let masks = need_masks(0, "遮罩")?;
            vec![mask_out((0..masks.len().max(nums.len())).map(|k| mask_adjust(cyc(&masks, k), &nums.params(k))).collect())]
        }
        Op::Text => vec![Some(Data::Text((0..nums.len().max(1)).flat_map(|k| text_node(&str_of(&nums.params(k), "text"), flag("split"), texts_at(ins, 0), texts_at(ins, 1))).collect()))],
        Op::VideoFrames => {
            let videos = match ins.first() {
                Some(Some(Data::Video(v))) if !v.is_empty() => v.clone(),
                _ => return Err("少一个视频".into()),
            };
            let bin = ffmpeg().ok_or("要 ffmpeg 才能从视频取帧：装上它（如 brew install ffmpeg）")?;
            let mut out = Vec::new();
            for (path, _) in &videos {
                out.extend(frames(&bin, path, num("start") as i64, u("every").max(1), u("max").max(1))?);
            }
            if out.is_empty() {
                return Err("没取到画面".into());
            }
            vec![image_out(out)]
        }
        Op::ImageSize => {
            let v = match ins.first() {
                Some(Some(Data::Image(v))) if !v.is_empty() => v,
                _ => return Err("少一张图".into()),
            };
            let nums = |f: &dyn Fn(&Px) -> u32| Some(Data::Number(v.iter().map(|x| f(x) as f64).collect()));
            vec![nums(&|x| x.w), nums(&|x| x.h), Some(Data::Number(vec![v.len() as f64]))]
        }
        Op::Rotate => {
            let imgs = need_images(0, "一张图")?;
            let masks = masks_at(ins, 1).filter(|v| !v.is_empty());
            let (turn, flip) = (ROTATIONS.iter().position(|r| *r == s("rotate")).unwrap_or(0), FLIPS.iter().position(|f| *f == s("flip")).unwrap_or(0));
            let mut out_i = Vec::new();
            let mut out_m = Vec::new();
            for (k, img) in imgs.iter().enumerate() {
                let (w, h) = img.dimensions();
                let turned = rotate_flip(img, turn, flip);
                out_m.push(match masks.as_ref() {
                    Some(v) => rotate_flip(&fitted(cyc(v, k), w, h), turn, flip),
                    None => GrayImage::new(turned.width(), turned.height()),
                });
                out_i.push(turned);
            }
            vec![image_out(out_i), mask_out(out_m)]
        }
        Op::SolidImage => {
            let one = |pk: &Params| -> Result<RgbaImage, String> {
                let [r, g, b] = parse_color(&str_of(pk, "color"))?;
                Ok(RgbaImage::from_pixel(num_of(pk, "width").max(1.0) as u32, num_of(pk, "height").max(1.0) as u32, image::Rgba([r, g, b, 255])))
            };
            vec![image_out((0..nums.len().max(1)).map(|k| one(&nums.params(k))).collect::<Result<_, _>>()?)]
        }
        Op::Stitch => {
            let a = need_images(0, "第一张图")?;
            let b = need_images(1, "图像2")?;
            let n = a.len().max(b.len()).max(nums.len());
            let out = (0..n)
                .map(|k| {
                    let pk = nums.params(k);
                    stitch(cyc(&a, k), cyc(&b, k), &str_of(&pk, "side"), pk.get("match").and_then(Value::as_bool).unwrap_or(true), num_of(&pk, "spacing").max(0.0) as u32)
                })
                .collect::<Result<_, _>>()?;
            vec![image_out(out)]
        }
        Op::ImageBatch => {
            let all: Vec<Px> = ins
                .iter()
                .flat_map(|d| match d {
                    Some(Data::Image(v)) => v.clone(),
                    _ => Vec::new(),
                })
                .collect();
            if all.is_empty() {
                return Err("少图".into());
            }
            vec![Some(Data::Image(all))]
        }
        Op::ImagePick => {
            let v = match ins.first() {
                Some(Some(Data::Image(v))) if !v.is_empty() => v,
                _ => return Err("少一张图".into()),
            };
            let len = v.len() as i64;
            let start = num("start") as i64;
            let from = if start < 0 { len + start } else { start };
            if from < 0 || from >= len {
                return Err(format!("只有 {len} 张，取不到起始 {start}"));
            }
            let to = (from + num("count").max(1.0) as i64).min(len);
            vec![Some(Data::Image(v[from as usize..to as usize].to_vec()))]
        }
        Op::MaskToImage => {
            let masks = need_masks(0, "遮罩")?;
            vec![image_out(masks.iter().map(ops::mask_to_image).collect())]
        }
        Op::MaskBounds => {
            let masks = need_masks(0, "遮罩")?;
            let boxes: Vec<[u32; 4]> = (0..masks.len().max(nums.len())).map(|k| mask_bounds(cyc(&masks, k), num_of(&nums.params(k), "padding").max(0.0) as u32)).collect();
            (0..4).map(|c| Some(Data::Number(boxes.iter().map(|b| b[c] as f64).collect()))).collect()
        }
        Op::Int | Op::Float => {
            let v = (0..nums.len().max(1)).map(|k| num_of(&nums.params(k), "value")).map(|x| if op == Op::Int { x.round() } else { x }).collect();
            vec![Some(Data::Number(v))]
        }
        Op::Math => {
            let v = (0..nums.len().max(1)).map(|k| math(&nums.params(k))).collect::<Result<_, _>>()?;
            vec![Some(Data::Number(v))]
        }
        _ => return super::more::run(op, p, &nums, ins, dirs).unwrap_or_else(|| Err("这个节点不在本机做".into())),
    };
    Ok(LocalOut { outs, shown: Vec::new(), texts: Vec::new() })
}

/// Rotate / Flip: `turn` quarter turns clockwise (`ROTATIONS`), then a flip (`FLIPS`).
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

/// A colour written #RRGGBB (or #RGB; the # may be left out).
pub(super) fn parse_color(s: &str) -> Result<[u8; 3], String> {
    let h = s.trim().trim_start_matches('#');
    let bad = || format!("颜色「{s}」看不懂：写成 #RRGGBB");
    let digits: Vec<u8> = h.chars().map(|c| c.to_digit(16).map(|d| d as u8)).collect::<Option<_>>().ok_or_else(bad)?;
    match digits.as_slice() {
        [] => Ok([0, 0, 0]),
        [r, g, b] => Ok([r * 17, g * 17, b * 17]),
        [r1, r2, g1, g2, b1, b2] => Ok([r1 * 16 + r2, g1 * 16 + g2, b1 * 16 + b2]),
        _ => Err(bad()),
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

/// Math: A and B by `op` (`MATH_OPS`), rounded as `round` says (`ROUNDINGS`).
fn math(p: &Params) -> Result<f64, String> {
    let (a, b) = (num_of(p, "a"), num_of(p, "b"));
    let op = str_of(p, "op");
    let r = match MATH_OPS.iter().position(|o| *o == op).unwrap_or(2) {
        0 => a + b,
        1 => a - b,
        2 => a * b,
        3 | 7 if b == 0.0 => return Err("B 是 0，除不了".into()),
        3 => a / b,
        4 => a.min(b),
        5 => a.max(b),
        6 => a.powf(b),
        _ => a.rem_euclid(b),
    };
    let r = match ROUNDINGS.iter().position(|o| *o == str_of(p, "round")).unwrap_or(0) {
        0 => r,
        1 => r.round(),
        k => {
            let m = [8.0, 16.0, 64.0][(k - 2).min(2)];
            (r / m).round() * m
        }
    };
    if !r.is_finite() {
        return Err("算出来不是一个数".into());
    }
    Ok(r)
}

/// Preview and Save: show what comes in (images, masks as grey pictures, videos or audio, text: the inputs in that
/// order). Save (a file name prefix) writes it to the outputs folder as `<prefix>_00001_.png` …; Preview writes its pictures
/// to the temp folder (emptied at start), as ComfyUI's.
fn output(save: Option<String>, ins: &[Option<Data>], dirs: &Dirs) -> Result<LocalOut, String> {
    let mut shown = Vec::new();
    let mut pictures: Vec<RgbaImage> = images_at(ins, 0).unwrap_or_default();
    pictures.extend(masks_at(ins, 1).unwrap_or_default().iter().map(ops::mask_to_image));
    let videos: Vec<PathBuf> = match ins.get(2) {
        Some(Some(Data::Video(v) | Data::Audio(v))) => v.iter().map(|(p, _)| p.clone()).collect(),
        _ => Vec::new(),
    };
    let texts = texts_at(ins, 3).unwrap_or_default();
    if pictures.is_empty() && videos.is_empty() && texts.is_empty() {
        return Err("什么都没接进来".into());
    }
    for img in &pictures {
        let (w, h) = img.dimensions();
        let png = imgops::png_rgba(w, h, img.as_raw());
        let path = match &save {
            Some(prefix) => crate::outputs::next_output(&dirs.outputs, prefix, "png"),
            None => crate::outputs::next_temp(&dirs.temp, "png"),
        };
        match std::fs::write(&path, &png) {
            Ok(()) => shown.push(picture(img, Some(path), Some(png))),
            Err(e) if save.is_some() => return Err(format!("没能保存：{e}")),
            Err(_) => shown.push(picture(img, None, Some(png))),
        }
    }
    for v in videos {
        // (Save copies a video into the outputs folder; Preview shows it where it is)
        let path = match &save {
            Some(prefix) if v.exists() && !v.starts_with(&dirs.outputs) => {
                let ext = v.extension().map(|e| e.to_string_lossy().into_owned()).unwrap_or_else(|| "mp4".into());
                let to = crate::outputs::next_output(&dirs.outputs, prefix, &ext);
                std::fs::copy(&v, &to).map_err(|e| format!("没能保存视频：{e}"))?;
                to
            }
            _ => v,
        };
        shown.push(Shown::Video(path));
    }
    if let Some(prefix) = &save
        && !texts.is_empty()
    {
        std::fs::write(crate::outputs::next_output(&dirs.outputs, prefix, "txt"), texts.join("\n")).map_err(|e| format!("没能保存文本：{e}"))?;
    }
    if save.is_some() {
        crate::outputs::touch();
    }
    Ok(LocalOut { outs: Vec::new(), shown, texts })
}

/// Adjust: blur, sharpen, brightness, contrast, saturation, invert, in that order (the defaults change nothing).
fn adjust(img: &RgbaImage, p: &Params) -> RgbaImage {
    let num = |k: &str, d: f64| p.get(k).and_then(Value::as_f64).unwrap_or(d) as f32;
    let mut out = img.clone();
    let blur = num("blur", 0.0);
    if blur > 0.0 {
        // (ComfyUI's sigma is relative to the radius: σ = sigma · radius px)
        let radius = (blur * 2.5).ceil().max(1.0) as u32;
        out = ops::blur(&out, radius, blur / radius as f32);
    }
    let sharpen = num("sharpen", 0.0);
    if sharpen > 0.0 {
        out = ops::sharpen(&out, 2, 0.5, sharpen * 0.1);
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
        out = ops::invert(&out);
    }
    out
}

/// Adjust Mask: threshold, grow, feather, invert, in that order (the defaults change nothing).
fn mask_adjust(m: &GrayImage, p: &Params) -> GrayImage {
    let num = |k: &str| p.get(k).and_then(Value::as_f64).unwrap_or(0.0);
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

/// Text: the text (or each line), {1} and {2} put in (else what comes in is added after); lists cycle.
pub fn text_node(text: &str, split: bool, one: Option<Vec<String>>, two: Option<Vec<String>>) -> Vec<String> {
    let base: Vec<String> = if split { text.lines().map(str::trim).filter(|l| !l.is_empty()).map(str::to_owned).collect() } else { vec![text.trim().to_owned()] };
    let base = if base.is_empty() { vec![String::new()] } else { base };
    let one = one.filter(|v| !v.is_empty());
    let two = two.filter(|v| !v.is_empty());
    let n = base.len().max(one.as_ref().map(Vec::len).unwrap_or(0)).max(two.as_ref().map(Vec::len).unwrap_or(0));
    (0..n)
        .map(|k| {
            let mut s = cyc(&base, k).clone();
            for (mark, list) in [("{1}", &one), ("{2}", &two)] {
                let Some(v) = list else { continue };
                let item = cyc(v, k);
                if s.contains(mark) {
                    s = s.replace(mark, item);
                } else if !item.trim().is_empty() {
                    s = if s.trim().is_empty() { item.clone() } else { format!("{s}, {item}") };
                }
            }
            s
        })
        .collect()
}

// ---------------------------------------------------------------- video (ffmpeg)

/// ffmpeg on this machine (an app started from the Dock does not have the shell's PATH: Homebrew's places too).
pub fn ffmpeg() -> Option<PathBuf> {
    let mut places: Vec<PathBuf> = std::env::var_os("PATH").map(|p| std::env::split_paths(&p).collect()).unwrap_or_default();
    places.extend(["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin"].map(PathBuf::from));
    let name = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
    places.into_iter().map(|d| d.join(name)).find(|p| p.is_file())
}

/// How many frames a video has (ffprobe beside ffmpeg; counted from its packets).
fn frame_count(ffmpeg: &Path, video: &Path) -> Option<i64> {
    let probe = ffmpeg.with_file_name(if cfg!(windows) { "ffprobe.exe" } else { "ffprobe" });
    let out = crate::proc::command(probe).args(["-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0"]).arg(video).stdin(Stdio::null()).output().ok()?;
    String::from_utf8_lossy(&out.stdout).trim().parse().ok()
}

/// Frames of a video as pictures: from frame `start` (negative: from the end, -1 the last), every `every`-th, at most
/// `max`.
fn frames(bin: &Path, video: &Path, start: i64, every: u32, max: u32) -> Result<Vec<RgbaImage>, String> {
    let start = if start < 0 {
        let n = frame_count(bin, video).ok_or("从结尾数帧要 ffprobe（和 ffmpeg 一起装的）")?;
        (n + start).max(0)
    } else {
        start
    };
    let dir = std::env::temp_dir().join(format!("korat-frames-{}-{}", std::process::id(), fastrand::u64(..)));
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let mut c = crate::proc::command(bin);
    c.args(["-v", "error", "-nostdin", "-y"]).arg("-i").arg(video);
    c.args(["-vf", &format!("select=gte(n\\,{start})*not(mod(n-{start}\\,{every}))"), "-fps_mode", "vfr", "-frames:v", &max.to_string()]);
    c.arg(dir.join("f%05d.png")).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::piped());
    let out = c.output().map_err(|e| format!("ffmpeg：{e}"))?;
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir).map(|r| r.filter_map(|e| e.ok().map(|e| e.path())).collect()).unwrap_or_default();
    files.sort();
    let imgs: Vec<RgbaImage> = files.iter().filter_map(|f| image::open(f).ok().map(|i| i.to_rgba8())).collect();
    let _ = std::fs::remove_dir_all(&dir);
    if imgs.is_empty() && !out.status.success() {
        return Err(format!("ffmpeg 没取到画面：{}", String::from_utf8_lossy(&out.stderr).trim()));
    }
    Ok(imgs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn text_fills_marks_and_splits_lines() {
        assert_eq!(text_node("a {1} b", false, Some(vec!["x".into(), "y".into()]), None), vec!["a x b", "a y b"]);
        assert_eq!(text_node("one\n\n two \nthree", true, None, None), vec!["one", "two", "three"]);
        assert_eq!(text_node("cat", false, Some(vec!["night".into()]), None), vec!["cat, night"]);
        assert_eq!(text_node("", false, Some(vec!["only".into()]), None), vec!["only"]);
        assert_eq!(text_node("{2} and {1}", true, Some(vec!["a".into()]), Some(vec!["b".into()])), vec!["b and a"]);
    }

    #[test]
    fn adjust_defaults_change_nothing() {
        let img = RgbaImage::from_fn(9, 7, |x, y| image::Rgba([(x * 20) as u8, (y * 30) as u8, 77, 255]));
        let p: Params = [("contrast", json!(1.0)), ("saturation", json!(1.0)), ("brightness", json!(0.0)), ("blur", json!(0.0)), ("sharpen", json!(0.0)), ("invert", json!(false))].into_iter().map(|(k, v)| (k.to_owned(), v)).collect();
        assert_eq!(adjust(&img, &p), img);
        let mut q = p.clone();
        q.insert("invert".into(), json!(true));
        assert_eq!(adjust(&img, &q)[(1, 1)][0], 255 - 20);
    }
}
