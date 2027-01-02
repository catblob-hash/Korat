//! 3D models, Gaussian splats and movements: what is done to them here, over `crate::mesh`. A model is read from its file
//! and written to a GLB of the temp folder by every node that changes it.

mod blender;
mod four;

use std::path::{Path, PathBuf};

pub(super) use four::{SLOTS, moves_file};
#[cfg(not(target_family = "wasm"))]
pub(crate) use four::rig_file;
pub(crate) use four::{apart, whole};
use image::{GrayImage, Luma, RgbaImage};
use serde_json::Value;

use super::defs::number_text;
use super::local::{Dirs, LocalOut, Nums, cyc, image_out, images_at, mask_out, masks_at, num_of, parse_color, str_of};
use super::{Data, Do, Params, Ty};
use crate::imgops;
use crate::mesh::raster::Ball;
use crate::mesh::{self, Scene, Shade, Tex, View, math, motion, ops, raster, shapes, simplify, splat};

const UPS: &[&str] = &["Y", "Z", "X"];
const MIRRORS: &[&str] = &["无", "X", "Y", "Z"];
const SIDES: &[&str] = &["最长边", "宽度", "高度", "深度"];
const ORIGINS: &[&str] = &["底面中心", "几何中心"];
const CUTS: &[&str] = &["部件", "松散块"];
const HARDNESS: &[&str] = &["按角度", "平滑", "平直"];
const WRAPS: &[&str] = &["原有 UV", "正面投影", "立方体投影"];
const SHADES: &[&str] = &["贴图", "白模", "线框"];
/// (which way is up in a file of splats; most of the programs that make them have it down along Y)
const SPLAT_UPS: &[&str] = &["Y", "-Y", "Z"];
const VIEWS: &[&str] = &["自定义", "六视图"];
const MOVES: &[&str] = &["旋转一周", "播放动画"];
/// Front, left, back, right, top, bottom, as yaw and pitch (left is the side at the left hand of who sees its front).
const SIX: [(f32, f32); 6] = [(0.0, 0.0), (-90.0, 0.0), (180.0, 0.0), (90.0, 0.0), (0.0, 90.0), (0.0, -90.0)];

pub fn run(op: Do, nums: &Nums, ins: &[Option<Data>], dirs: &Dirs) -> Result<LocalOut, String> {
    run_op(op, nums, ins, dirs)
}

fn flag(p: &Params, k: &str) -> bool {
    p.get(k).and_then(Value::as_bool).unwrap_or(false)
}
fn at(p: &Params, k: &str, of: &[&str]) -> usize {
    let v = str_of(p, k);
    of.iter().position(|x| *x == v).unwrap_or(0)
}
fn out(outs: Vec<Option<Data>>) -> Result<LocalOut, String> {
    Ok(LocalOut { outs, shown: Vec::new(), texts: Vec::new() })
}

/// The files wired into input `i`.
pub(super) fn files(ins: &[Option<Data>], i: usize, what: &str) -> Result<Vec<(PathBuf, u64)>, String> {
    match ins.get(i) {
        Some(Some(Data::Files(_, v) | Data::Video(v) | Data::Audio(v))) if !v.is_empty() => Ok(v.clone()),
        _ if what.starts_with(|c: char| c.is_ascii()) => Err(format!("少 {what}")),
        _ => Err(format!("少{what}")),
    }
}

/// Bytes as a file of the temp folder, and their hash.
pub(crate) fn put(bytes: &[u8], ext: &str, dirs: &Dirs) -> Result<(PathBuf, u64), String> {
    let path = crate::outputs::next_temp(&dirs.temp, ext);
    std::fs::write(&path, bytes).map_err(|e| format!("写不了 {}：{e}", path.display()))?;
    Ok((path, imgops::hash64(bytes)))
}

fn put_scene(s: &Scene, dirs: &Dirs) -> Result<(PathBuf, u64), String> {
    if s.faces() == 0 {
        return Err("做完一个面都不剩".into());
    }
    put(&mesh::gltf::write(s), "glb", dirs)
}

fn shade(p: &Params) -> Shade {
    [Shade::Textured, Shade::Clay, Shade::Wire][at(p, "shade", SHADES)]
}

/// The picture over its background (none written: as it is, clear where nothing is).
fn on(img: RgbaImage, p: &Params, key: &str) -> Result<RgbaImage, String> {
    let c = str_of(p, key);
    if c.trim().is_empty() { Ok(img) } else { Ok(raster::over(&img, parse_color(&c)?)) }
}

fn solid(img: &RgbaImage) -> GrayImage {
    GrayImage::from_fn(img.width(), img.height(), |x, y| Luma([img.get_pixel(x, y)[3]]))
}

/// A picture's brightness.
fn bright(img: &RgbaImage) -> GrayImage {
    GrayImage::from_fn(img.width(), img.height(), |x, y| {
        let p = img.get_pixel(x, y);
        Luma([(0.299 * f32::from(p[0]) + 0.587 * f32::from(p[1]) + 0.114 * f32::from(p[2])).round() as u8])
    })
}

fn upright(s: splat::Splats, p: &Params) -> splat::Splats {
    match at(p, "up", SPLAT_UPS) {
        1 => s.flipped(),
        2 => s.upright(),
        _ => s,
    }
}

/// What is looked at from many sides: read once.
#[derive(Clone)]
enum Thing {
    Mesh(Scene, Ball),
    Splats(splat::Splats, Ball),
    /// A model at any moment of one of its movements.
    Moving(Scene, mesh::bones::Bones, usize, Ball),
}

impl Thing {
    fn load(ty: Ty, path: &Path, p: &Params) -> Result<Thing, String> {
        Ok(if ty == Ty::Splat {
            let s = upright(splat::load(path)?, p);
            let b = s.ball();
            Thing::Splats(s, b)
        } else {
            let s = mesh::load(path)?;
            let b = s.ball();
            Thing::Mesh(s, b)
        })
    }

    /// The same in one of its movements, seen from where all of that is in view (it has none: as it stands).
    fn posed(ty: Ty, path: &Path, p: &Params, clip: usize) -> Result<Thing, String> {
        let Some((s, b, clip)) = Some(ty).filter(|t| *t == Ty::Mesh).and_then(|_| four::moving(path, clip)) else { return Thing::load(ty, path, p) };
        const LOOKS: usize = 24;
        let long = b.clips[clip].long();
        let corners: Vec<mesh::V3> = (0..=LOOKS)
            .flat_map(|k| {
                let x = b.posed(&s, Some((&b.clips[clip], long * k as f32 / LOOKS as f32))).bounds();
                (0..8).map(move |c| std::array::from_fn(|i| if c >> i & 1 == 1 { x.hi[i] } else { x.lo[i] }))
            })
            .collect();
        let ball = Ball::of(&math::Bounds::of(&corners), corners.iter());
        Ok(Thing::Moving(s, b, clip, ball))
    }

    /// As it is at a moment.
    fn at(&self, seconds: f64) -> std::borrow::Cow<'_, Thing> {
        match self {
            Thing::Moving(s, b, clip, ball) => std::borrow::Cow::Owned(Thing::Mesh(b.posed(s, Some((&b.clips[*clip], seconds as f32))), *ball)),
            t => std::borrow::Cow::Borrowed(t),
        }
    }

    fn seen(&self, v: &View, w: u32, h: u32) -> RgbaImage {
        match self {
            Thing::Mesh(s, b) | Thing::Moving(s, _, _, b) => raster::render_in(s, v, b, w, h),
            Thing::Splats(s, b) => splat::render_in(s, v, b, w, h),
        }
    }
}

/// What is wired into a node that renders: its kind, its files (a model's: put together).
fn things(ins: &[Option<Data>], dirs: &Dirs) -> Result<(Ty, Vec<(PathBuf, u64)>), String> {
    let v = files(ins, 0, "3D 模型")?;
    let ty = ins[0].as_ref().map_or(Ty::Mesh, Data::ty);
    Ok((ty, if ty == Ty::Mesh { whole(&ins[..SLOTS.min(ins.len())], dirs)? } else { v }))
}

/// Where a model goes: its up made up, mirrored, sized, turned about X, then Y, then Z, moved.
fn turned(p: &Params) -> math::M4 {
    let sm = |k: &str| num_of(p, k) as f32;
    let up = match at(p, "up", UPS) {
        1 => math::about(0, -90.0),
        2 => math::about(2, 90.0),
        _ => math::ONE,
    };
    let mut size = [sm("scale"); 3];
    if let Some(axis) = at(p, "mirror", MIRRORS).checked_sub(1) {
        size[axis] = -size[axis];
    }
    let steps = [math::scaled(size), math::about(0, sm("rx")), math::about(1, sm("ry")), math::about(2, sm("rz")), math::moved([sm("x"), sm("y"), sm("z")])];
    steps.iter().fold(up, |m, x| math::times(x, &m))
}

/// What a model is, in the interface's language.
fn words(i: &ops::Info) -> String {
    let cm = |v: f32| number_text((f64::from(v) * 1e4).round() / 1e4);
    let mut lines = vec![format!("{} 个面，{} 个顶点", i.faces, i.vertices), format!("宽 {}、高 {}、深 {} 米", cm(i.size[0]), cm(i.size[1]), cm(i.size[2]))];
    lines.push(if i.pieces == i.parts { format!("{} 个零件", i.parts) } else { format!("{} 个零件，{} 个连着的块", i.parts, i.pieces) });
    if i.materials > 0 {
        lines.push(format!("{} 种材质，{} 张贴图", i.materials, i.pictures));
    }
    lines.push(if i.open == 0 { "封闭".into() } else { format!("有 {} 条开口的边", i.open) });
    if i.bones > 0 || i.moves > 0 {
        lines.push(format!("{} 根骨骼，{} 段动画", i.bones, i.moves));
    }
    lines.iter().map(|l| crate::i18n::tr(l).to_string()).collect::<Vec<_>>().join("\n")
}

fn run_op(op: Do, nums: &Nums, ins: &[Option<Data>], dirs: &Dirs) -> Result<LocalOut, String> {
    let models = || files(ins, 0, "3D 模型");
    let sm = |p: &Params, k: &str| num_of(p, k) as f32;
    // (one model in, one out, item by item)
    let each = |f: &dyn Fn(&mut Scene, &Params, usize) -> Result<(), String>| -> Result<LocalOut, String> {
        let v = models()?;
        let made = (0..v.len().max(nums.len()))
            .map(|k| {
                let mut s = mesh::load(&cyc(&v, k).0)?;
                f(&mut s, &nums.params(k), k)?;
                put_scene(&s, dirs)
            })
            .collect::<Result<Vec<_>, _>>()?;
        out(vec![Some(Data::Files(Ty::Mesh, made))])
    };
    let view = |p: &Params| View { yaw: sm(p, "yaw"), pitch: sm(p, "pitch"), zoom: sm(p, "zoom").max(1e-3), shade: shade(p), flat: flag(p, "flat"), ..View::default() };
    let picture_of = |v: Option<Vec<RgbaImage>>, k: usize| v.filter(|v| !v.is_empty()).map(|v| cyc(&v, k).clone());
    match op {
        Do::MeshInfo => {
            let all: Vec<ops::Info> = models()?.iter().map(|(p, _)| mesh::load(p).map(|s| ops::info(&s))).collect::<Result<_, _>>()?;
            let n = |f: &dyn Fn(&ops::Info) -> f64| Some(Data::Number(all.iter().map(f).collect()));
            let texts: Vec<String> = all.iter().map(words).collect();
            // (what is not closed has no inside)
            let volume = |i: &ops::Info| if i.open == 0 { i.volume.abs() } else { 0.0 };
            let outs = vec![n(&|i| i.faces as f64), n(&|i| f64::from(i.size[0])), n(&|i| f64::from(i.size[1])), n(&|i| f64::from(i.size[2])), n(&volume), Some(Data::Bool(all.iter().map(|i| i.open == 0).collect())), Some(Data::Text(texts))];
            out(outs)
        }
        Do::Render3d => {
            let (ty, v) = things(ins, dirs)?;
            let (mut color, mut mask, mut depth, mut normal) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let mut held: Option<((usize, String, usize), Thing)> = None;
            for k in 0..v.len().max(nums.len()) {
                let p = nums.params(k);
                // (many views of one thing: read once)
                let which = (k % v.len(), str_of(&p, "up"), num_of(&p, "clip").max(0.0) as usize);
                if held.as_ref().is_none_or(|h| h.0 != which) {
                    let clip = which.2;
                    held = Some((which, Thing::posed(ty, &cyc(&v, k).0, &p, clip)?));
                }
                let thing = held.as_ref().unwrap().1.at(num_of(&p, "time"));
                let (w, h, view) = (num_of(&p, "width") as u32, num_of(&p, "height") as u32, view(&p));
                let sides = if at(&p, "views", VIEWS) == 1 { SIX.to_vec() } else { vec![(view.yaw, view.pitch)] };
                for (yaw, pitch) in sides {
                    let view = View { yaw, pitch, ..view };
                    let img = thing.seen(&view, w, h);
                    mask.push(solid(&img));
                    color.push(on(img, &p, "background")?);
                    depth.push(raster::over(&thing.seen(&View { shade: Shade::Depth, ..view }, w, h), [0; 3]));
                    if ty != Ty::Splat {
                        normal.push(raster::over(&thing.seen(&View { shade: Shade::Normal, ..view }, w, h), [128, 128, 255]));
                    }
                }
            }
            out(vec![image_out(color), mask_out(mask), image_out(depth), image_out(normal)])
        }
        Do::Render3dVideo => {
            let bin = super::n_media::need_ffmpeg()?;
            let (ty, v) = things(ins, dirs)?;
            let made = (0..v.len().max(nums.len()))
                .map(|k| {
                    let p = nums.params(k);
                    let (size, fps, view, ground) = ((num_of(&p, "width") as u32, num_of(&p, "height") as u32), num_of(&p, "fps"), view(&p), parse_color(&str_of(&p, "background"))?);
                    let count = |seconds: f64| ((seconds * fps).round() as usize).max(1);
                    if ty == Ty::Motion {
                        let m = motion::load(&cyc(&v, k).0)?;
                        let at = motion::pictures(&m, &view, size.0, size.1);
                        return super::n_media::film(&bin, size, fps, count(m.length()), dirs, &|i| raster::over(&at(i as f64 / fps), ground));
                    }
                    let thing = if at(&p, "motion", MOVES) == 1 { Thing::posed(ty, &cyc(&v, k).0, &p, num_of(&p, "clip").max(1.0) as usize)? } else { Thing::load(ty, &cyc(&v, k).0, &p)? };
                    if let Thing::Moving(_, b, clip, _) = &thing {
                        let frames = count(f64::from(b.clips[*clip].long()));
                        return super::n_media::film(&bin, size, fps, frames, dirs, &|i| raster::over(&thing.at(i as f64 / fps).seen(&view, size.0, size.1), ground));
                    }
                    let frames = count(num_of(&p, "seconds"));
                    super::n_media::film(&bin, size, fps, frames, dirs, &|i| raster::over(&thing.seen(&View { yaw: view.yaw + 360.0 * i as f32 / frames as f32, ..view }, size.0, size.1), ground))
                })
                .collect::<Result<Vec<_>, _>>()?;
            out(vec![Some(Data::Video(made))])
        }
        Do::MeshTransform => each(&|s, p, _| {
            ops::transform(s, &turned(p));
            Ok(())
        }),
        Do::MeshPlace => {
            let v = whole(&ins[..SLOTS], dirs)?;
            let made = (0..v.len().max(nums.len()))
                .map(|k| {
                    let p = nums.params(k);
                    let m = turned(&p);
                    let (mut s, mut bones) = mesh::apart(&cyc(&v, k).0)?;
                    ops::transform(&mut s, &m);
                    bones.iter_mut().for_each(|b| b.placed(&m));
                    put(&mesh::gltf::write_with(&s, bones.as_ref()), "glb", dirs)
                })
                .collect::<Result<Vec<_>, String>>()?;
            out(apart(&made, dirs)?)
        }
        Do::MeshPreview => {
            let v = whole(&ins[..SLOTS], dirs)?;
            super::local::show(&[None, None, Some(Data::Files(Ty::Mesh, v)), None], dirs)
        }
        Do::MeshToBlender => {
            let v = whole(&ins[..SLOTS], dirs)?;
            // (of kinds that Blender reads as they are meant, and that are one file; the others as GLB)
            let files = v
                .iter()
                .map(|(p, _)| {
                    let own = p.extension().and_then(|e| e.to_str()).unwrap_or_default().to_ascii_lowercase();
                    if ["glb", "fbx", "usdz"].contains(&own.as_str()) { Ok(p.clone()) } else { save(p, "glb", &mut |ext| crate::outputs::next_temp(&dirs.temp, ext)) }
                })
                .collect::<Result<Vec<_>, _>>()?;
            let name = str_of(&nums.params(0), "name");
            let name = if name.trim().is_empty() { "Korat" } else { name.trim() };
            out(vec![Some(Data::Text(vec![blender::send(&files, name)?]))])
        }
        Do::MeshSave => {
            let v = whole(&ins[..SLOTS], dirs)?;
            let mut o = super::n_save::save(nums, &[Some(Data::Files(Ty::Mesh, v))], dirs)?;
            let files = o.shown.iter().filter_map(|s| if let super::local::Shown::File(_, p) = s { Some(p.clone()) } else { None });
            let files = files.map(|p| std::fs::read(&p).map(|b| (p.clone(), imgops::hash64(&b))).map_err(|e| format!("读不了 {}：{e}", p.display()))).collect::<Result<Vec<_>, _>>()?;
            o.outs = vec![Some(Data::Files(Ty::File, files))];
            Ok(o)
        }
        Do::MeshNormalize => each(&|s, p, _| {
            // (0 is the longest, then width, height, depth)
            let side = at(p, "measure", SIDES).checked_sub(1).unwrap_or(3);
            ops::normalize(s, sm(p, "size"), side, at(p, "origin", ORIGINS) == 0);
            Ok(())
        }),
        Do::MeshSimplify => each(&|s, p, _| {
            simplify::simplify(s, num_of(p, "faces").max(4.0) as usize, flag(p, "seams"));
            Ok(())
        }),
        Do::MeshSmooth => each(&|s, p, _| {
            ops::smooth(s, sm(p, "strength"), num_of(p, "rounds") as usize);
            Ok(())
        }),
        Do::MeshRepair => each(&|s, p, _| {
            ops::repair(s, sm(p, "least") / 100.0, num_of(p, "hole").max(0.0) as usize);
            Ok(())
        }),
        Do::MeshNormals => each(&|s, p, _| {
            let angle = match at(p, "mode", HARDNESS) {
                1 => 180.0,
                2 => 0.0,
                _ => sm(p, "angle"),
            };
            for part in &mut s.parts {
                ops::creased(part, angle);
                if flag(p, "flip") {
                    ops::flip(part);
                }
            }
            Ok(())
        }),
        Do::MeshMerge => {
            let mut all = Vec::new();
            for (path, _) in (0..ins.len()).filter_map(|i| files(ins, i, "").ok()).flatten() {
                all.push(mesh::load(&path)?);
            }
            if all.is_empty() {
                return Err("少 3D 模型".into());
            }
            let p = nums.params(0);
            if flag(&p, "row") {
                let mut x = 0.0;
                for s in &mut all {
                    let b = s.bounds();
                    ops::transform(s, &math::moved([x - b.lo[0], 0.0, 0.0]));
                    x += b.size()[0] + sm(&p, "gap");
                }
                let half = (x - sm(&p, "gap")) / 2.0;
                all.iter_mut().for_each(|s| ops::transform(s, &math::moved([-half, 0.0, 0.0])));
            }
            out(vec![Some(Data::Files(Ty::Mesh, vec![put_scene(&ops::merge(&all), dirs)?]))])
        }
        Do::MeshSplit => {
            let v = models()?;
            let mut made = Vec::new();
            for k in 0..v.len().max(nums.len()) {
                let p = nums.params(k);
                let s = mesh::load(&cyc(&v, k).0)?;
                let pieces = if at(&p, "by", CUTS) == 0 { ops::by_part(&s) } else { ops::by_piece(&s, sm(&p, "least") / 100.0) };
                if pieces.len() > 4096 {
                    return Err(format!("拆出来有 {} 块，太多了", pieces.len()));
                }
                for s in &pieces {
                    made.push(put_scene(s, dirs)?);
                }
            }
            out(vec![Some(Data::Files(Ty::Mesh, made))])
        }
        Do::MeshTexture => {
            if (1..5).all(|i| ins.get(i).is_none_or(Option::is_none)) {
                return Err("少贴图".into());
            }
            each(&|s, p, k| {
                match at(p, "wrap", WRAPS) {
                    0 if s.parts.iter().any(|p| p.uv.is_empty()) => return Err("这个模型有部分没有 UV：换一种映射方式".into()),
                    0 => {}
                    n => ops::project(s, n == 2),
                }
                let mask = |i: usize| masks_at(ins, i).filter(|v| !v.is_empty()).map(|v| cyc(&v, k).clone());
                let (rough, metal) = (mask(3), mask(4));
                // (glTF has both in one picture; what is not wired: rough all over, no metal)
                let metal = rough.as_ref().or(metal.as_ref()).map(|m| m.dimensions()).map(|(w, h)| {
                    let get = |m: &Option<GrayImage>, x: u32, y: u32, or: u8| m.as_ref().map_or(or, |m| m.get_pixel(x * m.width() / w, y * m.height() / h)[0]);
                    Tex::png("metallic_roughness", &RgbaImage::from_fn(w, h, |x, y| image::Rgba([255, get(&rough, x, y, 255), get(&metal, x, y, 0), 255])))
                });
                let color = picture_of(images_at(ins, 1), k).map(|i| Tex::png("color", &i));
                let normal = picture_of(images_at(ins, 2), k).map(|i| Tex::png("normal", &i));
                ops::dress(s, ops::Dress { color, normal, metal });
                Ok(())
            })
        }
        Do::MeshTextures => {
            let (mut color, mut normal, mut rough, mut metal, mut glow) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for (path, _) in models()? {
                let s = mesh::load(&path)?;
                let get = |t: Option<usize>| -> Result<Option<RgbaImage>, String> { t.map(|t| s.images[t].image().cloned()).transpose() };
                for m in &s.materials {
                    color.extend(get(m.base_tex)?);
                    normal.extend(get(m.normal_tex)?);
                    glow.extend(get(m.glow_tex)?);
                    if let Some(t) = get(m.metal_tex)? {
                        let one = |c: usize| GrayImage::from_fn(t.width(), t.height(), |x, y| Luma([t.get_pixel(x, y)[c]]));
                        rough.push(one(1));
                        metal.push(one(2));
                    }
                }
            }
            if color.is_empty() && normal.is_empty() && rough.is_empty() && glow.is_empty() {
                return Err("这个模型没有贴图".into());
            }
            out(vec![image_out(color), image_out(normal), mask_out(rough), mask_out(metal), image_out(glow)])
        }
        Do::MeshFromHeight | Do::MeshExtrudeMask => {
            let relief = op == Do::MeshFromHeight;
            let shape: Vec<GrayImage> = if relief { images_at(ins, 0).map(|v| v.iter().map(bright).collect()) } else { masks_at(ins, 0) }.filter(|v| !v.is_empty()).ok_or(if relief { "少高度图" } else { "少遮罩" })?;
            let made = (0..shape.len().max(nums.len()))
                .map(|k| {
                    let p = nums.params(k);
                    let m = cyc(&shape, k);
                    let mut s = if relief {
                        let turned = flag(&p, "invert").then(|| GrayImage::from_fn(m.width(), m.height(), |x, y| Luma([255 - m.get_pixel(x, y)[0]])));
                        shapes::relief(turned.as_ref().unwrap_or(m), sm(&p, "size"), sm(&p, "high"), sm(&p, "slab"), num_of(&p, "points") as usize)
                    } else {
                        shapes::extrude(m, sm(&p, "size"), sm(&p, "depth"), sm(&p, "plain"))?
                    };
                    if let Some(i) = picture_of(images_at(ins, 1), k) {
                        ops::dress(&mut s, ops::Dress { color: Some(Tex::png("color", &i)), ..Default::default() });
                    }
                    put_scene(&s, dirs)
                })
                .collect::<Result<Vec<_>, _>>()?;
            out(vec![Some(Data::Files(Ty::Mesh, made))])
        }
        Do::MeshPrimitive => {
            let made = (0..nums.len().max(1))
                .map(|k| {
                    let p = nums.params(k);
                    put_scene(&shapes::shape(at(&p, "shape", &shapes::SHAPES), [sm(&p, "w"), sm(&p, "h"), sm(&p, "d")], num_of(&p, "sides") as usize), dirs)
                })
                .collect::<Result<Vec<_>, _>>()?;
            out(vec![Some(Data::Files(Ty::Mesh, made))])
        }
        Do::SplatConvert => {
            let v = files(ins, 0, "高斯泼溅")?;
            let made = (0..v.len().max(nums.len()))
                .map(|k| {
                    let p = nums.params(k);
                    let to = crate::outputs::next_temp(&dirs.temp, &str_of(&p, "format"));
                    splat::save(&upright(splat::load(&cyc(&v, k).0)?, &p), &to)?;
                    let bytes = std::fs::read(&to).map_err(|e| format!("读不了 {}：{e}", to.display()))?;
                    Ok((to, imgops::hash64(&bytes)))
                })
                .collect::<Result<Vec<_>, String>>()?;
            out(vec![Some(Data::Files(Ty::Splat, made))])
        }
        _ => Err("这个节点不在本机做".into()),
    }
}

/// Saves a model where `to` says for the ending it gets: its file as it is where the format is its own (or as it is), else read and written
/// anew. (A format of several files is always written anew: what it names lies beside the first.)
pub(super) fn save(path: &Path, format: &str, to: &mut dyn FnMut(&str) -> PathBuf) -> Result<PathBuf, String> {
    let own = path.extension().and_then(|e| e.to_str()).unwrap_or("glb").to_ascii_lowercase();
    let ext = match (format, own.as_str()) {
        (super::n_save::AS_IS, "gltf") => "glb",
        (super::n_save::AS_IS, x) => x,
        (f, _) => f,
    };
    let to = to(ext);
    if ext == own && !matches!(ext, "obj" | "gltf") {
        super::n_save::copied(path, &to)?;
    } else if ext == "glb" {
        // (the one of them that has what moves it)
        let (s, bones) = mesh::apart(path)?;
        std::fs::write(&to, mesh::gltf::write_with(&s, bones.as_ref())).map_err(|e| format!("没能保存：{e}"))?;
    } else {
        mesh::save(&mesh::load(path)?, &to)?;
    }
    Ok(to)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::graph::Px;
    use crate::graph::local::Shown;

    fn dirs(what: &str) -> Dirs {
        let d = std::env::temp_dir().join(format!("korat-mesh-{what}-{}-{}", std::process::id(), fastrand::u64(..)));
        Dirs { outputs: d.join("output"), temp: d.join("temp"), inputs: d.join("input"), origin: None }
    }

    /// What a node makes of these, its other widgets as they come.
    fn run(op: Do, kv: &[(&str, Value)], ins: Vec<Option<Data>>, d: &Dirs) -> Result<LocalOut, String> {
        let mut p: Params = kv.iter().map(|(k, v)| ((*k).to_owned(), v.clone())).collect();
        for w in &super::super::def(op).widgets {
            p.entry(w.key().to_owned()).or_insert(w.default_value());
        }
        let mut ins = ins;
        ins.resize(super::super::def(op).inputs.len(), None);
        super::super::local::run_local(op, &p, &ins, Default::default(), d)
    }
    fn first(o: Result<LocalOut, String>) -> Data {
        o.unwrap().outs.into_iter().next().flatten().unwrap()
    }
    fn scenes(d: &Data) -> Vec<Scene> {
        let Data::Files(Ty::Mesh, v) = d else { panic!("{d:?}") };
        v.iter().map(|(p, _)| mesh::load(p).unwrap()).collect()
    }
    fn sizes(d: &Option<Data>) -> Vec<(u32, u32)> {
        match d {
            Some(Data::Image(v) | Data::Mask(v)) => v.iter().map(|p| (p.w, p.h)).collect(),
            other => panic!("no pictures: {other:?}"),
        }
    }

    #[test]
    fn models_go_through() {
        let d = dirs("through");
        let ball = first(run(Do::MeshPrimitive, &[("shape", json!("球体")), ("w", json!(2.0))], vec![], &d));
        let cube = first(run(Do::MeshPrimitive, &[], vec![], &d));
        let small = scenes(&first(run(Do::MeshSimplify, &[("faces", json!(500))], vec![Some(ball.clone())], &d)));
        assert!(small[0].faces() <= 500 && small[0].faces() > 400);
        let fitted = scenes(&first(run(Do::MeshNormalize, &[("size", json!(0.5)), ("measure", json!("宽度"))], vec![Some(ball.clone())], &d)));
        assert!((fitted[0].bounds().size()[0] - 0.5).abs() < 1e-3);
        let turned = scenes(&first(run(Do::MeshTransform, &[("rz", json!(90.0)), ("x", json!(3.0)), ("mirror", json!("X"))], vec![Some(ball.clone())], &d)));
        let b = turned[0].bounds();
        assert!((b.size()[1] - 2.0).abs() < 1e-2 && (b.middle()[0] - 2.5).abs() < 1e-2, "{b:?}");
        assert!(ops::info(&turned[0]).volume > 0.0, "mirrored, it still faces out");
        let both = first(run(Do::MeshMerge, &[("row", json!(true)), ("gap", json!(0.5))], vec![Some(ball.clone()), Some(cube.clone())], &d));
        assert!((scenes(&both)[0].bounds().size()[0] - 3.5).abs() < 1e-3);
        assert_eq!(scenes(&first(run(Do::MeshSplit, &[("by", json!("松散块"))], vec![Some(both.clone())], &d))).len(), 2);
        // (a list and a list of numbers: item by item)
        let mut ins = vec![Some(both.clone())];
        ins.resize(super::super::def(Do::MeshSimplify).inputs.len(), None);
        let faces = super::super::def(Do::MeshSimplify).inputs.iter().position(|s| s.widget == Some("faces")).unwrap();
        ins[faces] = Some(Data::Number(vec![300.0, 100.0]));
        assert_eq!(scenes(&first(run(Do::MeshSimplify, &[], ins, &d))).len(), 2);
        let i = run(Do::MeshInfo, &[], vec![Some(cube.clone())], &d).unwrap();
        assert!(matches!(&i.outs[0], Some(Data::Number(v)) if *v == [12.0]) && matches!(&i.outs[5], Some(Data::Bool(v)) if *v == [true]));
        assert!(matches!(&i.outs[6], Some(Data::Text(t)) if t[0].starts_with("12 ")));
        for op in [Do::MeshSmooth, Do::MeshRepair, Do::MeshNormals] {
            assert_eq!(scenes(&first(run(op, &[], vec![Some(ball.clone())], &d))).len(), 1);
        }
        assert!(run(Do::MeshInfo, &[], vec![None], &d).is_err());
        for f in crate::graph::ability::choices(Do::SaveAny, "mesh_format") {
            let o = run(Do::SaveAny, &[("mesh_format", json!(f)), ("prefix", json!("3d/t"))], vec![Some(cube.clone())], &d).unwrap();
            let Shown::File(Ty::Mesh, p) = &o.shown[0] else { panic!("{f}") };
            assert!(p.starts_with(&d.outputs) && ops::info(&mesh::load(p).unwrap()).faces == 12, "{f}");
        }
    }

    #[test]
    fn pictures_on_models_and_of_them() {
        let d = dirs("pictures");
        let red = Data::Image(vec![Px::rgba(RgbaImage::from_pixel(8, 8, image::Rgba([220, 10, 10, 255])))]);
        let half = Data::Mask(vec![Px::gray(GrayImage::from_pixel(4, 4, Luma([128])))]);
        let cube = first(run(Do::MeshPrimitive, &[], vec![], &d));
        let made = first(run(Do::MeshTexture, &[("wrap", json!("立方体投影"))], vec![Some(cube.clone()), Some(red.clone()), None, Some(half.clone())], &d));
        let t = run(Do::MeshTextures, &[], vec![Some(made.clone())], &d).unwrap();
        assert_eq!((sizes(&t.outs[0]), sizes(&t.outs[2]), sizes(&t.outs[1])), (vec![(8, 8)], vec![(4, 4)], vec![]), "a texture there is none of: an empty list, and the node is done");
        assert!(run(Do::MeshTexture, &[], vec![Some(cube.clone())], &d).is_err_and(|e| e.contains("少贴图")));
        let r = run(Do::Render3d, &[("width", json!(96)), ("height", json!(64)), ("background", json!("#00ff00"))], vec![Some(made.clone())], &d).unwrap();
        assert!(r.outs.iter().all(|o| sizes(o) == [(96, 64)]));
        let Some(Data::Image(v)) = &r.outs[0] else { panic!() };
        let p = v[0].to_rgba();
        assert!(p.get_pixel(48, 32)[0] > 120 && p.get_pixel(48, 32)[1] < 80 && p.get_pixel(1, 1).0 == [0, 255, 0, 255]);
        // six views in one list, each what a view of its own is
        let small = [("width", json!(32)), ("height", json!(24)), ("flat", json!(true))];
        let six = run(Do::Render3d, &[&small[..], &[("views", json!("六视图"))]].concat(), vec![Some(made.clone())], &d).unwrap();
        assert!(six.outs.len() == 4 && six.outs.iter().all(|o| sizes(o) == [(32, 24); 6]));
        let Some(Data::Image(v)) = &six.outs[0] else { panic!() };
        for (px, (yaw, pitch)) in v.iter().zip(SIX) {
            let Some(Data::Image(one)) = &run(Do::Render3d, &[&small[..], &[("yaw", json!(yaw)), ("pitch", json!(pitch))]].concat(), vec![Some(made.clone())], &d).unwrap().outs[0] else { panic!() };
            assert_eq!(px.hash, one[0].hash, "{yaw} {pitch}");
        }
        let relief = first(run(Do::MeshFromHeight, &[("points", json!(16))], vec![Some(red.clone()), Some(red.clone())], &d));
        assert_eq!(scenes(&relief)[0].images.len(), 1);
        let plate = first(run(Do::MeshExtrudeMask, &[], vec![Some(Data::Mask(vec![Px::gray(GrayImage::from_pixel(16, 8, Luma([255])))]))], &d));
        assert_eq!(ops::info(&scenes(&plate)[0]).open, 0);
    }

    /// What a mesh comes from, as its four kinds of data and one again: the very file where nothing is another, that file with another picture where only that
    /// is, one made anew else.
    #[test]
    fn four_kinds_of_data_and_one_again() {
        let d = dirs("four");
        std::fs::create_dir_all(&d.temp).unwrap();
        let path = d.temp.join("hero.glb");
        std::fs::write(&path, mesh::tests_kinds::dressed_glb()).unwrap();
        let file = (path.clone(), 7);
        let four = apart(std::slice::from_ref(&file), &d).unwrap();
        let [Some(Data::Files(Ty::Mesh, m)), Some(Data::Image(t)), Some(Data::Image(n)), Some(Data::Files(Ty::Rig, r))] = &four[..] else { panic!("{four:?}") };
        assert_eq!((m.len(), t.len(), n.len(), r.len()), (1, 2, 2, 1));
        // nothing is another: it is the file it was
        assert_eq!(whole(&four, &d).unwrap(), [file.clone()]);
        // (the mesh alone has nothing on it and does not move)
        let bare = &whole(&[four[0].clone(), None, None, None], &d).unwrap()[0];
        assert!(mesh::load(&bare.0).unwrap().materials.iter().all(|m| m.base_tex.is_none()) && mesh::moving(&bare.0).is_none());
        // another texture on the first material: the rest of the file as it was, what moves it too
        let red = Px::rgba(RgbaImage::from_fn(8, 8, |x, _| image::Rgba([250, x as u8, 0, 255])));
        let painted = [four[0].clone(), Some(Data::Image(vec![red.clone(), t[1].clone()])), four[2].clone(), four[3].clone()];
        let made = whole(&painted, &d).unwrap();
        let s = mesh::load(&made[0].0).unwrap();
        assert_eq!((s.materials.len(), s.images[s.materials[0].base_tex.unwrap()].image().unwrap().get_pixel(2, 0).0), (3, [250, 2, 0, 255]));
        assert!(mesh::moving(&made[0].0).is_some());
        assert_eq!(whole(&painted, &d).unwrap(), made, "made once");
        // two sets of textures: two models. One: every material's. Three: nobody can tell whose
        let sets = |v: Vec<Px>| whole(&[four[0].clone(), Some(Data::Image(v)), four[2].clone(), four[3].clone()], &d);
        assert_eq!((sets(vec![red.clone(), t[1].clone(), t[0].clone(), t[1].clone()]).unwrap().len(), sets(vec![red.clone(); 3]).err().unwrap().contains("对不上")), (2, true));
        assert_eq!(sets(vec![red.clone(), t[1].clone(), t[0].clone(), t[1].clone()]).unwrap()[1], file);
        let all = mesh::load(&sets(vec![red.clone()]).unwrap()[0].0).unwrap();
        assert!(all.parts.iter().all(|p| all.materials[p.material.unwrap()].base_tex.is_some()));
        // no wire for what moves it: it does not; for its textures: it has none
        let still = &whole(&[four[0].clone(), four[1].clone(), four[2].clone(), None], &d).unwrap()[0];
        assert!(mesh::moving(&still.0).is_none() && mesh::load(&still.0).unwrap().materials[0].base_tex.is_some());
        // two models in a list, one that moves
        let stone = first(run(Do::MeshPrimitive, &[], vec![], &d));
        let Data::Files(_, stone) = stone else { panic!() };
        let both = apart(&[stone[0].clone(), file.clone()], &d).unwrap();
        assert_eq!(whole(&both, &d).unwrap(), [stone[0].clone(), file.clone()]);
        // its file is another by now: put together of what there is
        std::fs::write(&path, b"gone").unwrap();
        let again = &whole(&four, &d).unwrap()[0];
        assert!(again.0 != path && mesh::moving(&again.0).is_some() && mesh::load(&again.0).unwrap().materials[0].normal_tex.is_some());

        // ---- through the nodes: moved with its bones, posed, saved
        let place = run(Do::MeshPlace, &[("x", json!(3.0))], again_four(again, &d), &d).unwrap().outs;
        let moved_file = &whole(&place, &d).unwrap()[0];
        let (a, b) = (mesh::moving(&again.0).unwrap(), mesh::moving(&moved_file.0).unwrap());
        let (x, y) = (a.scene(Some(10)).bounds(), b.scene(Some(10)).bounds());
        assert!((y.lo[0] - x.lo[0] - 3.0).abs() < 1e-3 && (y.hi[1] - x.hi[1]).abs() < 1e-3, "{x:?} {y:?}");
        let small = [("width", json!(48)), ("height", json!(48)), ("yaw", json!(90.0)), ("pitch", json!(0.0))];
        let posed = |clip: i32, time: f64| match &run(Do::Render3d, &[&small[..], &[("clip", json!(clip)), ("time", json!(time))]].concat(), place.clone(), &d).unwrap().outs[1] {
            Some(Data::Mask(v)) => v[0].hash,
            _ => panic!(),
        };
        assert!(posed(1, 0.0) != posed(1, 0.37) && posed(1, 0.37) == posed(1, 9.0) && posed(2, 0.6) != posed(2, 0.1));
        let o = run(Do::MeshSave, &[("mesh_format", json!("glb"))], place.clone(), &d).unwrap();
        let (Shown::File(Ty::Mesh, p), Some(Data::Files(Ty::File, f))) = (&o.shown[0], &o.outs[0]) else { panic!() };
        assert!(*p == f[0].0 && p.starts_with(&d.outputs) && mesh::moving(p).is_some());
        assert!(matches!(&run(Do::MeshPreview, &[], place.clone(), &d).unwrap().shown[0], Shown::File(Ty::Mesh, p) if p == &moved_file.0));
        assert!(run(Do::MeshSave, &[], vec![None], &d).err().unwrap().contains("少"));
        let _ = std::fs::remove_dir_all(d.temp.parent().unwrap());
    }

    fn again_four(f: &(PathBuf, u64), d: &Dirs) -> Vec<Option<Data>> {
        apart(std::slice::from_ref(f), d).unwrap()
    }

    /// A node that renders has the options of what is wired into it, and an output of normals for a 3D model alone.
    #[test]
    fn what_is_wired_says_what_shows() {
        use crate::app::App;
        use crate::graph::{Graph, Op, refresh_families};
        let dir = std::env::temp_dir().join(format!("korat-mesh-kinds-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut app = App::new(dir.clone(), std::sync::Arc::new(|| {}));
        app.demo = true;
        app.graph = Graph::new(1, 1);
        std::fs::create_dir_all(app.inputs_dir()).unwrap();
        for f in ["a.splat", "a.bvh", "a.glb"] {
            std::fs::write(app.inputs_dir().join(f), []).unwrap();
        }
        let g = &mut app.graph;
        let (ring, cloud, any) = (g.add(Op::MeshPrimitive, 0.0, 0.0), g.add(Op::SplatConvert, 0.0, 0.0), g.add(Op::LoadFile, 0.0, 0.0));
        let (image, film) = (g.add(Op::Render3d, 0.0, 0.0), g.add(Op::Render3dVideo, 0.0, 0.0));
        let shown = |app: &mut App, from: Option<u64>, file: &str| {
            for id in [image, film] {
                app.graph.disconnect(id, 0);
                if let Some(from) = from {
                    let _ = app.graph.connect(from, 0, id, 0);
                }
            }
            app.graph.node_mut(any).unwrap().params.insert("file".into(), json!(file));
            refresh_families(app);
            let has = |id: u64, keys: &[&'static str]| keys.iter().copied().filter(|k| app.graph.node(id).unwrap().shows_widget(k)).collect::<Vec<_>>();
            (has(image, &["shade", "up"]), app.graph.node(image).unwrap().shows_output(3), has(film, &["shade", "up", "seconds"]))
        };
        let (mesh, splats) = ((vec!["shade"], true, vec!["shade", "seconds"]), (vec!["up"], false, vec!["up", "seconds"]));
        assert_eq!(shown(&mut app, None, ""), mesh, "nothing wired");
        assert_eq!((shown(&mut app, Some(ring), ""), shown(&mut app, Some(any), "a.glb")), (mesh.clone(), mesh));
        assert_eq!((shown(&mut app, Some(cloud), ""), shown(&mut app, Some(any), "a.splat")), (splats.clone(), splats));
        assert_eq!(shown(&mut app, Some(any), "a.bvh").2, Vec::<&str>::new(), "a motion has its own length and looks");
        assert_eq!(shown(&mut app, Some(any), ""), (vec!["shade", "up"], true, vec!["shade", "up", "seconds"]), "not known yet: what each has");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn splats_and_movements() {
        let d = dirs("splats");
        std::fs::create_dir_all(&d.temp).unwrap();
        let s = splat::Splats { pos: vec![[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]], size: vec![[0.2; 3]; 2], turn: vec![[0.0, 0.0, 0.0, 1.0]; 2], color: vec![[1.0, 0.0, 0.0, 0.95], [0.0, 0.0, 1.0, 0.95]], ..Default::default() };
        let path = d.temp.join("a.ply");
        splat::save(&s, &path).unwrap();
        let s = Data::Files(Ty::Splat, vec![(path, 1)]);
        let top = |up: &str| {
            let o = run(Do::Render3d, &[("width", json!(64)), ("height", json!(64)), ("pitch", json!(0.0)), ("up", json!(up))], vec![Some(s.clone())], &d).unwrap();
            assert_eq!(o.outs.iter().map(|o| sizes(o).len()).collect::<Vec<_>>(), [1, 1, 1, 0], "splats have no normals");
            let Some(Data::Image(v)) = &o.outs[0] else { panic!() };
            let p = v[0].to_rgba();
            let c = (0..32).map(|y| p.get_pixel(32, y).0).max_by_key(|p| p[3]).unwrap();
            c[2] > c[0]
        };
        assert!(top("Y") && !top("-Y"));
        let Data::Files(Ty::Splat, v) = first(run(Do::SplatConvert, &[("format", json!("spz"))], vec![Some(s.clone())], &d)) else { panic!() };
        assert_eq!(splat::load(&v[0].0).unwrap().len(), 2);
        if super::super::n_media::need_ffmpeg().is_err() {
            return;
        }
        let bvh = d.temp.join("a.bvh");
        std::fs::write(&bvh, mesh::tests::BVH).unwrap();
        let film = first(run(Do::Render3dVideo, &[("width", json!(64)), ("height", json!(64)), ("fps", json!(60))], vec![Some(Data::Files(Ty::Motion, vec![(bvh, 2)]))], &d));
        assert_eq!(super::super::n_media::tests::frames(&film), 4);
        let cube = first(run(Do::MeshPrimitive, &[], vec![], &d));
        for thing in [cube, s] {
            let film = first(run(Do::Render3dVideo, &[("width", json!(65)), ("height", json!(33)), ("fps", json!(10)), ("seconds", json!(1.0))], vec![Some(thing)], &d));
            assert_eq!(super::super::n_media::tests::frames(&film), 10);
        }
        // a model that moves: as long as its movement is; one that does not turns once, whatever it is asked
        let dancer = d.temp.join("dancer.glb");
        std::fs::write(&dancer, crate::demo::dancer()).unwrap();
        let play = |thing: Data| first(run(Do::Render3dVideo, &[("width", json!(64)), ("height", json!(64)), ("fps", json!(10)), ("seconds", json!(1.0)), ("motion", json!("播放动画"))], vec![Some(thing)], &d));
        let cube = first(run(Do::MeshPrimitive, &[], vec![], &d));
        assert_eq!([Data::Files(Ty::Mesh, vec![(dancer, 3)]), cube].map(|t| super::super::n_media::tests::frames(&play(t))), [20, 10]);
    }
}
