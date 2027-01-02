//! STL, binary and text: millimetres, Z up. It has loose triangles: corners at one place are joined, and stay sharp where
//! the faces meet at an angle.

use super::math::*;
use super::{Part, Scene, ops};

/// The edges sharper than this stay so, where a file has no normals of its own that say.
pub const SHARP: f32 = 35.0;

pub fn read(b: &[u8]) -> Result<Scene, String> {
    let mut p = Part::default();
    let mut put = |v: V3| {
        let k = p.pos.len() as u32;
        // (Z up, in millimetres)
        p.pos.push([v[0] * 0.001, v[2] * 0.001, -v[1] * 0.001]);
        if k % 3 == 2 {
            p.tris.push([k - 2, k - 1, k]);
        }
    };
    let count = b.get(80..84).map_or(0, |n| u32::from_le_bytes(n.try_into().unwrap()) as usize);
    // (a binary one may start with "solid" too: its size tells)
    if b.len() >= 84 && (b.len() as u64 == 84 + count as u64 * 50 || !b.trim_ascii_start().starts_with(b"solid")) {
        for t in b[84..].chunks_exact(50).take(count) {
            for c in t[12..48].chunks_exact(12) {
                put(std::array::from_fn(|i| f32::from_le_bytes(c[i * 4..i * 4 + 4].try_into().unwrap())));
            }
        }
    } else {
        for l in String::from_utf8_lossy(b).lines() {
            if let Some(rest) = l.trim_start().strip_prefix("vertex") {
                let v: Vec<f32> = rest.split_ascii_whitespace().filter_map(|x| x.parse().ok()).collect();
                put(v.try_into().map_err(|_| "STL 里有读不懂的顶点")?);
            }
        }
    }
    p.pos.truncate(p.tris.len() * 3);
    ops::weld(&mut p, 0.0);
    ops::creased(&mut p, SHARP);
    Ok(Scene::of(p))
}

pub fn write(s: &Scene) -> Vec<u8> {
    let mut out = vec![0u8; 80];
    out[..5].copy_from_slice(b"Korat");
    out.extend((s.faces() as u32).to_le_bytes());
    for p in &s.parts {
        for t in &p.tris {
            let c = t.map(|i| p.pos[i as usize]).map(|v| [v[0] * 1000.0, -v[2] * 1000.0, v[1] * 1000.0]);
            let n = unit(cross(sub(c[1], c[0]), sub(c[2], c[0])));
            for v in std::iter::once(n).chain(c) {
                v.iter().for_each(|x| out.extend(x.to_le_bytes()));
            }
            out.extend([0, 0]);
        }
    }
    out
}
