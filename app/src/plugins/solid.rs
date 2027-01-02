//! 3D models between the wires and a plugin: what it has are numbers (`korat_plugin_host::solid`); the files are read and written here.

use std::path::Path;
use std::sync::Arc;

use korat_plugin_host::{Pixels, solid as p};

use crate::mesh::bones::{Bone, Bones, Clip, Hang, Track, Way, What};
use crate::mesh::{Alpha, Material, Part, Scene, Tex, four};

const WHAT: [What; 3] = [What::Move, What::Turn, What::Size];
const WAY: [Way; 3] = [Way::Step, Way::Linear, Way::Cubic];

pub fn mesh_of(path: &Path) -> Result<p::Mesh, String> {
    let (s, _, _) = four::read(path)?;
    let picture = |t: Option<usize>| -> Result<Option<Pixels>, String> {
        let Some(t) = t else { return Ok(None) };
        let img = s.images[t].image()?;
        Ok(Some(Pixels { w: img.width(), h: img.height(), px: Arc::new(img.as_raw().clone()) }))
    };
    let mut materials = Vec::new();
    for m in &s.materials {
        let [base, normal, metal, glow, shade] = m.texs();
        let (cutoff, blend) = match m.alpha {
            Alpha::Solid => (None, false),
            Alpha::Cut(at) => (Some(at), false),
            Alpha::Blend => (None, true),
        };
        materials.push(p::Material {
            name: m.name.clone(),
            tint: m.base,
            metallic: m.metallic,
            roughness: m.roughness,
            emission: m.glow,
            cutoff,
            blend,
            both_sides: m.both_sides,
            maps: [picture(base)?, picture(normal)?, picture(metal)?, picture(glow)?, picture(shade)?],
        });
    }
    let part = |x: Part| p::Part { name: x.name, material: x.material.unwrap_or(0) as u32, positions: x.pos, normals: x.normals, uv: x.uv, colors: x.colors, faces: x.tris };
    Ok(p::Mesh { parts: s.parts.into_iter().map(part).collect(), materials })
}

/// A mesh a plugin gave, looked through: each of its lists has one a vertex or none, and names nothing there is not.
pub fn scene(m: p::Mesh) -> Result<Scene, String> {
    let mut s = Scene::default();
    for x in m.materials {
        let mut at = |k: usize| -> Result<Option<usize>, String> {
            let Some(px) = &x.maps[k] else { return Ok(None) };
            let img = image::RgbaImage::from_raw(px.w, px.h, px.px.to_vec()).ok_or("a picture that is none")?;
            Ok(Some(s.put(Tex::png(p::MAPS[k], &img))))
        };
        let [base_tex, normal_tex, metal_tex, glow_tex, shade_tex] = [at(0)?, at(1)?, at(2)?, at(3)?, at(4)?];
        s.materials.push(Material {
            name: x.name,
            base: x.tint,
            base_tex,
            normal_tex,
            metal_tex,
            glow: x.emission,
            glow_tex,
            shade_tex,
            metallic: x.metallic,
            roughness: x.roughness,
            alpha: x.cutoff.map_or(if x.blend { Alpha::Blend } else { Alpha::Solid }, Alpha::Cut),
            both_sides: x.both_sides,
            was: None,
        });
    }
    for x in m.parts {
        let n = x.positions.len();
        for (what, has) in [("normals", x.normals.len()), ("uv", x.uv.len()), ("colors", x.colors.len())] {
            if has != 0 && has != n {
                return Err(format!("the part {:?} has {n} positions and {has} {what}", x.name));
            }
        }
        if let Some(f) = x.faces.iter().flatten().find(|i| **i as usize >= n) {
            return Err(format!("the part {:?} has {n} positions and a face of vertex {f}", x.name));
        }
        if x.material as usize >= s.materials.len().max(1) {
            return Err(format!("the part {:?} is of material {}, and there are {}", x.name, x.material, s.materials.len()));
        }
        s.parts.push(Part { name: x.name, material: Some(x.material as usize), pos: x.positions, normals: x.normals, uv: x.uv, colors: x.colors, tris: x.faces });
    }
    s.checked().map_err(|_| "a mesh without faces".into())
}

pub fn rig_of(path: &Path) -> Result<p::Rig, String> {
    let b = crate::mesh::apart(path)?.1.ok_or("a rig without bones")?;
    let which = |of: &[What; 3], w: What| of.iter().position(|x| *x == w).unwrap_or(0) as u8;
    Ok(p::Rig {
        bones: b.bones.into_iter().map(|b| p::Bone { name: b.name, parent: b.up.map(|u| u as u32), translation: b.rest.0, rotation: b.rest.1, scale: b.rest.2 }).collect(),
        skins: b
            .skins
            .iter()
            .map(|s| p::Skin { bones: s.iter().map(|j| j.0 as u32).collect(), inverse_bind: s.iter().map(|j| std::array::from_fn(|i| j.1[i / 4][i % 4])).collect() })
            .collect(),
        parts: b.hangs.into_iter().map(|h| h.map(|h| p::Weights { skin: h.skin as u32, starts: h.from, bones: h.pulls.iter().map(|x| x.0).collect(), weights: h.pulls.iter().map(|x| x.1).collect() })).collect(),
        animations: b
            .clips
            .into_iter()
            .map(|c| p::Animation { name: c.name, tracks: c.tracks.into_iter().map(|t| p::Track { bone: t.bone as u32, what: which(&WHAT, t.what), way: WAY.iter().position(|w| *w == t.way).unwrap_or(1) as u8, times: t.times, values: t.values }).collect() })
            .collect(),
    })
}

/// A rig a plugin gave, of one of these meshes: the first it fits, and that.
pub fn bones<'a>(r: p::Rig, meshes: impl IntoIterator<Item = &'a Scene>) -> Result<(&'a Scene, Bones), String> {
    let skin = |s: p::Skin| {
        if s.bones.len() != s.inverse_bind.len() {
            return Err(format!("a skin of {} bones and {} matrices", s.bones.len(), s.inverse_bind.len()));
        }
        Ok(s.bones.iter().zip(&s.inverse_bind).map(|(b, m)| (*b as usize, std::array::from_fn(|c| std::array::from_fn(|r| m[c * 4 + r])))).collect())
    };
    let hang = |w: Option<p::Weights>| {
        w.map(|w| if w.bones.len() == w.weights.len() { Ok(Hang { skin: w.skin as usize, from: w.starts, pulls: w.bones.into_iter().zip(w.weights).collect() }) } else { Err(format!("{} bones and {} weights", w.bones.len(), w.weights.len())) }).transpose()
    };
    let b = Bones {
        bones: r.bones.into_iter().map(|b| Bone { name: b.name, up: b.parent.map(|p| p as usize), rest: (b.translation, b.rotation, b.scale) }).collect(),
        skins: r.skins.into_iter().map(skin).collect::<Result<_, String>>()?,
        hangs: r.parts.into_iter().map(hang).collect::<Result<_, String>>()?,
        clips: r
            .animations
            .into_iter()
            .map(|a| Clip { name: a.name, tracks: a.tracks.into_iter().map(|t| Track { bone: t.bone as usize, what: WHAT[usize::from(t.what).min(2)], way: WAY[usize::from(t.way).min(2)], times: t.times, values: t.values }).collect() })
            .collect(),
    };
    let s = meshes.into_iter().find(|s| b.fits(s)).ok_or("a rig that is of no mesh the node gives or got: it has a part for each of the mesh's, with a start for each vertex and one more")?;
    let checked = b.checked(&s.parts).map_err(|_| "a rig whose bones, skins or weights name what is not there (a bone comes after the one it hangs from)")?;
    Ok((s, checked))
}
