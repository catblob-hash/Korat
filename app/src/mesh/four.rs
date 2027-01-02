//! A model as the four kinds of data the wires carry: its mesh, a texture a material, its normal maps, and what moves it. The first three are of use
//! alone; the last is of its mesh. What is taken apart here goes together again without loss; what else a material has (metal, roughness, glow) stays
//! with the mesh.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use image::{Rgba, RgbaImage};

use super::bones::{Bones, Hang};
use super::math::*;
use super::{Material, Scene, Tex};

/// The side of a picture that is all one colour, for a material that has a colour and no texture.
pub const PLAIN: u32 = 64;
/// A normal map that says nothing.
pub const FLAT: [u8; 4] = [128, 128, 255, 255];

/// A material's picture, and its file as the model had it.
pub struct Picture {
    pub img: RgbaImage,
    pub came: Option<Arc<Tex>>,
}

pub struct Four {
    pub mesh: Scene,
    /// One a material of the mesh's.
    pub textures: Vec<Picture>,
    /// The same, or none at all.
    pub normals: Vec<Picture>,
    pub bones: Option<Bones>,
    /// Which of the file's materials each of the mesh's is (none: the file has none for some part).
    pub materials: Vec<Option<usize>>,
}

fn plain(c: [u8; 4]) -> Picture {
    Picture { img: RgbaImage::from_pixel(PLAIN, PLAIN, Rgba(c)), came: None }
}

/// The colour of a picture that is all one.
pub fn one_colour(img: &RgbaImage) -> Option<[u8; 4]> {
    let first = img.pixels().next()?;
    img.pixels().all(|p| p == first).then_some(first.0)
}

fn seen(c: [f32; 4]) -> [u8; 4] {
    let s = |v: f32| (if v <= 0.003_130_8 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 } * 255.0).round().clamp(0.0, 255.0) as u8;
    [s(c[0]), s(c[1]), s(c[2]), (c[3] * 255.0).round().clamp(0.0, 255.0) as u8]
}

fn light(c: [u8; 4]) -> [f32; 4] {
    let l = |v: u8| {
        let v = f32::from(v) / 255.0;
        if v <= 0.040_45 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
    };
    [l(c[0]), l(c[1]), l(c[2]), f32::from(c[3]) / 255.0]
}

/// A model as it is in its file, with only the materials its parts have, and one for the parts that have none.
pub fn read(path: &Path) -> Result<(Scene, Option<Bones>, Vec<Option<usize>>), String> {
    let (mut s, bones) = super::apart(path)?;
    let mut used: Vec<Option<usize>> = s.parts.iter().map(|p| p.material).collect();
    used.sort_by_key(|m| m.unwrap_or(usize::MAX));
    used.dedup();
    let had = std::mem::take(&mut s.materials);
    s.materials = used.iter().map(|m| m.map_or_else(Material::default, |m| had[m].clone())).collect();
    for p in &mut s.parts {
        p.material = used.iter().position(|u| *u == p.material);
    }
    Ok((s, bones, used))
}

/// How many materials a model has here: at least one.
pub fn materials(path: &Path) -> Result<usize, String> {
    read(path).map(|r| r.2.len())
}

pub fn apart(path: &Path) -> Result<Four, String> {
    let (mut mesh, bones, materials) = read(path)?;
    let (mut textures, mut normals) = (Vec::new(), Vec::new());
    let images = mesh.images.clone();
    // (one that cannot be drawn, KTX2, stays with the mesh)
    let get = |t: &mut Option<usize>| {
        let tex = images.get((*t)?)?;
        let img = tex.image().ok()?.clone();
        *t = None;
        Some(Picture { img, came: Some(tex.clone()) })
    };
    for m in &mut mesh.materials {
        textures.push(get(&mut m.base_tex).unwrap_or_else(|| {
            let base = m.was.unwrap_or(m.base);
            if m.base_tex.is_none() {
                (m.was, m.base) = (Some(base), [1.0; 4]);
            }
            plain(seen(base))
        }));
        normals.push(get(&mut m.normal_tex));
    }
    let any = normals.iter().any(Option::is_some);
    let normals = if any { normals.into_iter().map(|n| n.unwrap_or_else(|| plain(FLAT))).collect() } else { Vec::new() };
    Ok(Four { mesh, textures, normals, bones, materials })
}

/// What a picture that takes a material's texture's place is to it.
pub enum Is {
    /// All one colour (the material's own, where it is what that looks like).
    Colour([f32; 4]),
    Picture,
}

pub fn is(m: &Material, img: &RgbaImage) -> Is {
    match one_colour(img) {
        Some(c) => Is::Colour(m.was.filter(|w| seen(*w) == c).unwrap_or_else(|| light(c))),
        None => Is::Picture,
    }
}

/// Whether a picture can lie on a material's parts.
pub fn lies(s: &Scene, material: usize) -> Result<(), String> {
    if s.parts.iter().any(|p| p.material == Some(material) && p.uv.is_empty()) { Err("网格有部分没有 UV，贴图贴不上去".into()) } else { Ok(()) }
}

/// A model of its parts. `textures`, `normals`: one a material, as [`apart`] gives them, or none (the mesh's own, if it still has any); `moves`: what moves
/// it, with the mesh that is of (none: the mesh's own).
pub fn whole(mesh: &Path, textures: &[Arc<Tex>], normals: &[Arc<Tex>], moves: Option<&Path>) -> Result<(Scene, Option<Bones>), String> {
    let (mut s, own, _) = read(mesh)?;
    let mut put: Vec<(*const Tex, usize)> = Vec::new();
    for k in 0..s.materials.len() {
        for (list, normal) in [(textures, false), (normals, true)] {
            let Some(t) = list.get(k) else { continue };
            let img = t.image()?;
            let what = if normal { one_colour(img).map_or(Is::Picture, |_| Is::Colour([1.0; 4])) } else { is(&s.materials[k], img) };
            let tex = match what {
                Is::Colour(c) => {
                    if !normal {
                        // (a texture nobody can draw is under its material's colour still)
                        let kept = s.materials[k].base_tex.filter(|_| seen(s.materials[k].base) == seen(c));
                        (s.materials[k].base, s.materials[k].base_tex) = (c, kept);
                    }
                    if normal { None } else { continue }
                }
                Is::Picture => {
                    lies(&s, k)?;
                    let at = Arc::as_ptr(t);
                    Some(put.iter().find(|p| p.0 == at).map(|p| p.1).unwrap_or_else(|| {
                        s.images.push(t.clone());
                        put.push((at, s.images.len() - 1));
                        s.images.len() - 1
                    }))
                }
            };
            let m = &mut s.materials[k];
            if normal {
                m.normal_tex = tex.or(m.normal_tex.filter(|i| s.images[*i].image().is_err()));
            } else {
                m.base_tex = tex;
            }
        }
        if !textures.is_empty() {
            s.materials[k].was = None;
        }
    }
    let bones = match moves {
        Some(p) => {
            let (of, bones) = super::apart(p)?;
            Some(fitted(&s, &of, bones.ok_or("骨骼动画里没有骨骼")?)?)
        }
        None => own,
    };
    Ok((s, bones))
}

/// The bones of a mesh `of` for a mesh `s`: as they are where it is the same one; for the same shape with other vertices, each hangs as the nearest does.
fn fitted(s: &Scene, of: &Scene, b: Bones) -> Result<Bones, String> {
    if b.fits(s) {
        return Ok(b);
    }
    let (x, y) = (s.bounds(), of.bounds());
    let long = len(y.size()).max(1e-9);
    if len(sub(x.lo, y.lo)).max(len(sub(x.hi, y.hi))) > long * 0.03 {
        return Err("骨骼动画是另一个网格的".into());
    }
    // (all the skins as one, so that a part can hang from any of them)
    let starts: Vec<u32> = b.skins.iter().scan(0, |n, s| Some(std::mem::replace(n, *n + s.len() as u32))).collect();
    let cell = long / 48.0;
    let at = |p: V3| -> [i32; 3] { std::array::from_fn(|i| ((p[i] - y.lo[i]) / cell).floor() as i32) };
    let mut cells: HashMap<[i32; 3], Vec<(usize, usize)>> = HashMap::new();
    for (k, p) in of.parts.iter().enumerate() {
        p.pos.iter().enumerate().for_each(|(i, v)| cells.entry(at(*v)).or_default().push((k, i)));
    }
    let nearest = |p: V3| {
        let c = at(p);
        let mut best: Option<(f32, usize, usize)> = None;
        for r in 0..=200i32 {
            // (a ring past the one it was found in could still hold a nearer one)
            if best.is_some_and(|b| b.0 <= ((r - 1).max(0) as f32 * cell).powi(2)) {
                break;
            }
            for x in -r..=r {
                for y in -r..=r {
                    let step = if x.abs() == r || y.abs() == r { 1 } else { (2 * r).max(1) };
                    for z in (-r..=r).step_by(step as usize) {
                        for (k, i) in cells.get(&[c[0] + x, c[1] + y, c[2] + z]).into_iter().flatten() {
                            let d = sub(of.parts[*k].pos[*i], p);
                            let d = dot(d, d);
                            if best.is_none_or(|b| d < b.0) {
                                best = Some((d, *k, *i));
                            }
                        }
                    }
                }
            }
        }
        best.map(|b| (b.1, b.2))
    };
    let hangs = s
        .parts
        .iter()
        .map(|p| {
            let mut h = Hang { skin: 0, from: vec![0], pulls: Vec::new() };
            for v in &p.pos {
                if let Some((k, i)) = nearest(*v)
                    && let Some(t) = &b.hangs[k]
                {
                    h.pulls.extend(t.pulls[t.from[i] as usize..t.from[i + 1] as usize].iter().map(|(j, w)| (starts[t.skin] + j, *w)));
                }
                h.from.push(h.pulls.len() as u32);
            }
            (!h.pulls.is_empty()).then_some(h)
        })
        .collect();
    Bones { hangs, skins: vec![b.skins.concat()], ..b }.checked(&s.parts)
}
