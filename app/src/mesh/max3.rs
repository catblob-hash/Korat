//! 3DS: chunks in chunks, each its kind and how long it is. Meshes, their materials and pictures (beside it), Z up.

use std::collections::HashMap;

use super::math::*;
use super::obj::linear;
use super::{Alpha, Material, Part, Scene, Tex};

const BAD: &str = "3DS 坏了";

/// The chunks in a piece of the file.
fn chunks(b: &[u8]) -> impl Iterator<Item = (u16, &[u8])> {
    let mut at = 0;
    std::iter::from_fn(move || {
        let h = b.get(at..at + 6)?;
        let size = u32::from_le_bytes([h[2], h[3], h[4], h[5]]) as usize;
        let body = b.get(at + 6..at.checked_add(size)?)?;
        at += size;
        Some((u16::from_le_bytes([h[0], h[1]]), body))
    })
}
fn n16(b: &[u8], at: usize) -> Option<usize> {
    b.get(at..at + 2).map(|v| u16::from_le_bytes([v[0], v[1]]) as usize)
}
fn float(b: &[u8]) -> f32 {
    f32::from_le_bytes([b[0], b[1], b[2], b[3]])
}
/// A text that ends in 0, and what is after it.
fn text(b: &[u8]) -> Option<(String, &[u8])> {
    let end = b.iter().position(|c| *c == 0)?;
    Some((String::from_utf8_lossy(&b[..end]).into_owned(), &b[end + 1..]))
}
fn color(b: &[u8]) -> Option<V3> {
    chunks(b).find_map(|(k, v)| match (k, v) {
        (0x10 | 0x13, v) if v.len() >= 12 => Some([0, 4, 8].map(|i| float(&v[i..]))),
        (0x11 | 0x12, [r, g, b, ..]) => Some([*r, *g, *b].map(|v| linear(f32::from(v) / 255.0))),
        _ => None,
    })
}

pub fn read(b: &[u8], beside: &dyn Fn(&str) -> Option<Vec<u8>>) -> Result<Scene, String> {
    let (_, main) = chunks(b).find(|(k, _)| *k == 0x4D4D).ok_or(BAD)?;
    let (_, edit) = chunks(main).find(|(k, _)| *k == 0x3D3D).ok_or(BAD)?;
    let mut s = Scene::default();
    let mut names: HashMap<String, usize> = HashMap::new();
    for (_, m) in chunks(edit).filter(|(k, _)| *k == 0xAFFF) {
        let mut out = Material::default();
        for (k, v) in chunks(m) {
            match k {
                0xA000 => out.name = text(v).map(|t| t.0).unwrap_or_default(),
                0xA020 => {
                    if let Some(c) = color(v) {
                        (out.base[0], out.base[1], out.base[2]) = (c[0], c[1], c[2]);
                    }
                }
                0xA050 => {
                    let gone = chunks(v).find_map(|(k, v)| if k == 0x30 { n16(v, 0) } else { None }).unwrap_or(0);
                    if gone > 0 {
                        (out.base[3], out.alpha) = (1.0 - gone.min(100) as f32 / 100.0, Alpha::Blend);
                    }
                }
                0xA200 => {
                    let file = chunks(v).find_map(|(k, v)| if k == 0xA300 { text(v) } else { None }).map(|t| t.0).unwrap_or_default();
                    if let Some(b) = beside(&file) {
                        out.base_tex = Some(s.put(Tex::of(file.rsplit_once('.').map_or(&file, |(s, _)| s), b)));
                        (out.base[0], out.base[1], out.base[2]) = (1.0, 1.0, 1.0);
                    }
                }
                _ => {}
            }
        }
        names.insert(out.name.clone(), s.materials.len());
        s.materials.push(out);
    }
    for (_, o) in chunks(edit).filter(|(k, _)| *k == 0x4000) {
        let (name, inner) = text(o).ok_or(BAD)?;
        for (_, mesh) in chunks(inner).filter(|(k, _)| *k == 0x4100) {
            let list = |kind: u16| chunks(mesh).find(|(k, _)| *k == kind).map(|(_, v)| v);
            let Some(points) = list(0x4110).and_then(|v| v.get(2..2 + n16(v, 0)? * 12)) else { continue };
            // (Z up)
            let pos: Vec<V3> = points.chunks_exact(12).map(|c| [float(c), float(&c[8..]), -float(&c[4..])]).collect();
            let uv: Vec<[f32; 2]> = list(0x4140).and_then(|v| v.get(2..2 + n16(v, 0)? * 8)).unwrap_or_default().chunks_exact(8).map(|c| [float(c), 1.0 - float(&c[4..])]).collect();
            let Some(faces) = list(0x4120) else { continue };
            let count = n16(faces, 0).ok_or(BAD)?;
            let tris: Vec<[u32; 3]> = faces.get(2..2 + count * 8).ok_or(BAD)?.chunks_exact(8).map(|c| [0, 2, 4].map(|i| u32::from(u16::from_le_bytes([c[i], c[i + 1]])))).collect();
            let mut of: Vec<Option<usize>> = vec![None; count];
            for (_, g) in chunks(&faces[2 + count * 8..]).filter(|(k, _)| *k == 0x4130) {
                let (name, ids) = text(g).ok_or(BAD)?;
                let m = names.get(&name).copied();
                (0..n16(ids, 0).unwrap_or(0)).filter_map(|i| n16(ids, 2 + i * 2)).filter(|i| *i < count).for_each(|i| of[i] = m);
            }
            let mut used: Vec<Option<usize>> = of.clone();
            used.sort_unstable();
            used.dedup();
            for m in used {
                let mut p = Part { name: name.clone(), material: m, pos: pos.clone(), uv: uv.clone(), tris: tris.iter().zip(&of).filter(|(_, k)| **k == m).map(|(t, _)| *t).collect(), ..Part::default() };
                if p.tris.iter().flatten().all(|i| (*i as usize) < pos.len()) {
                    super::ops::compact(&mut p);
                }
                s.parts.push(p);
            }
        }
    }
    Ok(s)
}
