//! An example of a plugin for 3D models: one node gives a mesh, the other a rig (docs/plugins.md). What they get and give are numbers; the files are
//! Korat's.

use std::collections::HashMap;
use std::f32::consts::TAU;

use korat_plugin::{Animation, Bone, Call, Mesh, Part, Result, Rig, Skin, Track, Way, Weights, What, bail, plugin};

plugin!("../plugin.json", { "reduce" => reduce, "sway" => sway });

/// The corners of the box a mesh is in.
fn bounds(m: &Mesh) -> ([f32; 3], [f32; 3]) {
    m.parts.iter().flat_map(|p| &p.positions).fold(([f32::MAX; 3], [f32::MIN; 3]), |(lo, hi), p| (std::array::from_fn(|i| lo[i].min(p[i])), std::array::from_fn(|i| hi[i].max(p[i]))))
}

/// Vertices of one cell become one, where they are of one place in the picture too: so a texture's seams stay.
fn reduce(call: &mut Call) -> Result {
    let mut mesh = call.mesh("mesh")?;
    let (lo, hi) = bounds(&mesh);
    let cell = (0..3).map(|i| hi[i] - lo[i]).fold(0.0, f32::max) / call.number("cells")? as f32;
    if cell <= 0.0 {
        bail!("the mesh has no size");
    }
    for p in &mut mesh.parts {
        let mut known: HashMap<[i32; 5], u32> = HashMap::new();
        let (mut now, mut of) = (Part { name: std::mem::take(&mut p.name), material: p.material, ..Part::default() }, Vec::new());
        let mut count: Vec<f32> = Vec::new();
        for (k, v) in p.positions.iter().enumerate() {
            let uv = p.uv.get(k).copied().unwrap_or_default();
            let key = [((v[0] - lo[0]) / cell) as i32, ((v[1] - lo[1]) / cell) as i32, ((v[2] - lo[2]) / cell) as i32, (uv[0] * 16.0).floor() as i32, (uv[1] * 16.0).floor() as i32];
            let i = *known.entry(key).or_insert_with(|| {
                now.positions.push([0.0; 3]);
                now.normals.extend(p.normals.get(k).map(|_| [0.0; 3]));
                now.uv.extend(p.uv.get(k));
                now.colors.extend(p.colors.get(k));
                count.push(0.0);
                count.len() as u32 - 1
            });
            of.push(i);
            let i = i as usize;
            count[i] += 1.0;
            (0..3).for_each(|a| now.positions[i][a] += v[a]);
            if let Some(n) = p.normals.get(k) {
                (0..3).for_each(|a| now.normals[i][a] += n[a]);
            }
        }
        now.positions.iter_mut().zip(&count).for_each(|(v, n)| v.iter_mut().for_each(|x| *x /= n));
        for n in &mut now.normals {
            let long = n.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
            n.iter_mut().for_each(|x| *x /= long);
        }
        now.faces = p.faces.iter().map(|f| f.map(|i| of[i as usize])).filter(|f| f[0] != f[1] && f[1] != f[2] && f[0] != f[2]).collect();
        *p = now;
    }
    call.give("mesh", mesh);
    Ok(())
}

/// A chain of bones up the middle, each vertex between the two it is nearest to in height, and one animation.
fn sway(call: &mut Call) -> Result {
    let mesh = call.mesh("mesh")?;
    let (count, sweep, period) = (call.number("bones")? as usize, call.number("sweep")? as f32, call.number("period")? as f32);
    let (lo, hi) = bounds(&mesh);
    let step = (hi[1] - lo[1]) / count as f32;
    if step <= 0.0 {
        bail!("the mesh has no height");
    }
    let foot = [(lo[0] + hi[0]) / 2.0, lo[1], (lo[2] + hi[2]) / 2.0];
    let bones = (0..count).map(|k| Bone { name: format!("sway_{k}"), parent: k.checked_sub(1), translation: if k == 0 { foot } else { [0.0, step, 0.0] }, ..Bone::default() }).collect();
    // (what undoes each bone's place: a move back)
    let inverse_bind = (0..count).map(|k| [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -foot[0], -foot[1] - step * k as f32, -foot[2], 1.0]).collect();
    let hang = |p: &Part| {
        Weights::of(0, p.positions.iter().map(|v| {
            let at = ((v[1] - lo[1]) / step - 0.5).clamp(0.0, (count - 1) as f32);
            let (k, part) = (at as u32, at.fract());
            [(k, 1.0 - part), (k + 1, part)].into_iter().filter(|w| w.1 > 0.0)
        }))
    };
    const KEYS: usize = 16;
    let track = |bone: usize| Track {
        bone,
        what: What::Rotation,
        way: Way::Linear,
        times: (0..=KEYS).map(|t| t as f32 / KEYS as f32 * period).collect(),
        // (each a little behind the one it hangs from)
        values: (0..=KEYS).map(|t| (sweep / count as f32 * (t as f32 / KEYS as f32 * TAU - bone as f32 * 0.4).sin()).to_radians() / 2.0).map(|half| [0.0, 0.0, half.sin(), half.cos()]).collect(),
    };
    let rig = Rig {
        bones,
        skins: vec![Skin { bones: (0..count).collect(), inverse_bind }],
        parts: mesh.parts.iter().map(|p| Some(hang(p))).collect(),
        animations: vec![Animation { name: "sway".into(), tracks: (0..count).map(track).collect() }],
    };
    call.give("rig", rig);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use korat_plugin::{Value, json};

    /// A strip of squares, two wide and forty high.
    fn strip() -> Mesh {
        let positions: Vec<[f32; 3]> = (0..=40).flat_map(|y| [[-0.5, y as f32 / 20.0, 0.0], [0.5, y as f32 / 20.0, 0.0]]).collect();
        let faces = (0..40u32).flat_map(|y| [[2 * y, 2 * y + 1, 2 * y + 2], [2 * y + 1, 2 * y + 3, 2 * y + 2]]).collect();
        Mesh { parts: vec![Part { uv: positions.iter().map(|p| [p[0] + 0.5, p[1] / 2.0]).collect(), positions, faces, ..Part::default() }], materials: vec![] }
    }

    #[test]
    fn fewer_faces_of_the_same_shape() {
        let mut call = Call::with(json!({"cells": 10})).and("mesh", strip());
        reduce(&mut call).unwrap();
        let [Value::Mesh(m)] = call.given("mesh") else { panic!() };
        let p = &m.parts[0];
        assert!(p.faces.len() < 45 && p.faces.len() > 15 && p.uv.len() == p.positions.len(), "{}", p.faces.len());
        assert!(p.faces.iter().flatten().all(|i| (*i as usize) < p.positions.len()));
    }

    #[test]
    fn a_rig_for_every_vertex() {
        let mut call = Call::with(json!({"bones": 4, "sweep": 40, "period": 2})).and("mesh", strip());
        sway(&mut call).unwrap();
        let [Value::Rig(r)] = call.given("rig") else { panic!() };
        let w = r.parts[0].as_ref().unwrap();
        assert_eq!((r.bones.len(), w.starts.len(), r.animations[0].tracks.len()), (4, 83, 4));
        assert!((0..82).all(|v| (w.at(v).map(|x| x.1).sum::<f32>() - 1.0).abs() < 1e-5 && w.at(v).all(|x| x.0 < 4)));
    }
}
