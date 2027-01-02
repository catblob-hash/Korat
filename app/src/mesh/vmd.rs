//! MikuMikuDance's motions: turns of bones by name, without the body they are for. Shown on a plain one of its usual
//! proportions; a leg is bent so that its foot is where the motion puts it, as the program does.

use super::math::*;
use super::motion::{Joint, Motion};

/// A bone: what it is called (Shift JIS; a side's name before it), which one it hangs from, where it stands (its units,
/// front towards −Z).
struct Bone(&'static [u8], usize, V3);

const LEFT: &[u8] = b"\x8D\xB6";
const RIGHT: &[u8] = b"\x89\x45";
/// Bones in the middle: all, centre, groove, chest, upper chest, neck, head, waist.
const MIDDLE: [Bone; 8] = [
    Bone(b"\x91\x53\x82\xC4\x82\xCC\x90\x65", 0, [0.0, 0.0, 0.0]),
    Bone(b"\x83\x5A\x83\x93\x83\x5E\x81\x5B", 0, [0.0, 8.0, 0.0]),
    Bone(b"\x83\x4F\x83\x8B\x81\x5B\x83\x75", 1, [0.0, 8.2, 0.0]),
    Bone(b"\x8F\xE3\x94\xBC\x90\x67", 2, [0.0, 12.2, 0.0]),
    Bone(b"\x8F\xE3\x94\xBC\x90\x67\x32", 3, [0.0, 13.6, 0.0]),
    Bone(b"\x8E\xF1", 4, [0.0, 16.4, 0.2]),
    Bone(b"\x93\xAA", 5, [0.0, 17.3, 0.0]),
    Bone(b"\x89\xBA\x94\xBC\x90\x67", 2, [0.0, 12.2, 0.0]),
];
/// On each side: shoulder, arm, elbow, wrist, leg, foot's target (the numbers from 8 on are of this list).
const SIDE: [Bone; 6] = [
    Bone(b"\x8C\xA8", 4, [0.4, 15.9, 0.1]),
    Bone(b"\x98\x72", 8, [1.4, 15.6, 0.1]),
    Bone(b"\x82\xD0\x82\xB6", 9, [3.2, 14.0, 0.1]),
    Bone(b"\x8E\xE8\x8E\xF1", 10, [4.8, 12.5, 0.0]),
    Bone(b"\x91\xAB", 7, [0.9, 11.2, 0.0]),
    Bone(b"\x91\xAB\x82\x68\x82\x6A", 0, [1.0, 1.4, 0.2]),
];
/// How long a thigh and a shin are, and from an ankle to its toes, from a wrist to the fingers' end.
const LEG: [f32; 2] = [5.0, 4.9];
const TOES: V3 = [0.0, -1.1, 1.5];
const FINGERS: V3 = [0.9, -0.8, 0.0];

/// A bone's keys: when, how far it is moved, how it is turned.
type Keys = Vec<(u32, V3, Quat)>;

pub fn read(b: &[u8]) -> Result<Motion, String> {
    const BAD: &str = "VMD 读不懂";
    let n32 = |at: usize| b.get(at..at + 4).map(|v| u32::from_le_bytes([v[0], v[1], v[2], v[3]]));
    let f = |at: usize| b.get(at..at + 4).map(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]])).filter(|v| v.is_finite()).unwrap_or(0.0);
    let from = if b.starts_with(b"Vocaloid Motion Data file") { 40 } else { 50 };
    let count = n32(from).ok_or(BAD)? as usize;
    let rows = b.get(from + 4..).ok_or(BAD)?.chunks_exact(111).take(count);
    if rows.len() < count {
        return Err("VMD 不完整".into());
    }
    let bones: Vec<(Vec<u8>, usize, V3)> = {
        let mut all: Vec<_> = MIDDLE.iter().map(|b| (b.0.to_vec(), b.1, b.2)).collect();
        for (side, x) in [(LEFT, 1.0), (RIGHT, -1.0)] {
            let from = all.len() - 8;
            all.extend(SIDE.iter().map(|b| ([side, b.0].concat(), if b.1 >= 8 { b.1 + from } else { b.1 }, [b.2[0] * x, b.2[1], -b.2[2]])));
        }
        all
    };
    let mut keys: Vec<Keys> = vec![Vec::new(); bones.len()];
    for (i, row) in rows.enumerate() {
        let name = &row[..15];
        let name = &name[..name.iter().position(|c| *c == 0).unwrap_or(15)];
        let Some(k) = bones.iter().position(|b| b.0 == name) else { continue };
        let at = from + 4 + i * 111 + 19;
        // (its Z goes the other way)
        keys[k].push((n32(at - 4).unwrap_or(0), [f(at), f(at + 4), -f(at + 8)], [-f(at + 12), -f(at + 16), f(at + 20), f(at + 24)]));
    }
    keys.iter_mut().for_each(|k| k.sort_by_key(|k| k.0));
    let last = keys.iter().filter_map(|k| Some(k.last()?.0)).max().ok_or("VMD 里没有身体的动作")?.min(30 * 60 * 5);
    let mut m = Motion { step: 1.0 / 30.0, floor: true, ..Motion::default() };
    // hips, chest, neck, head; a side: shoulder, elbow, wrist, fingers, leg, knee, ankle, toes
    m.joints = vec![Joint::default(); 5];
    m.bones = vec![[0, 1], [1, 2], [2, 3], [3, 4]];
    for side in 0..2 {
        let o = 5 + side * 8;
        m.joints.extend((0..8).map(|_| Joint { side: side as u8 + 1, ..Joint::default() }));
        m.bones.extend([[2, o], [o, o + 1], [o + 1, o + 2], [o + 2, o + 3], [0, o + 4], [o + 4, o + 5], [o + 5, o + 6], [o + 6, o + 7]]);
    }
    for t in 0..=last {
        let mut at: Vec<M4> = Vec::with_capacity(bones.len());
        for (i, (_, up, stands)) in bones.iter().enumerate() {
            let (moves, turns) = between(&keys[i], t);
            let turn = turned(turns);
            at.push(if i == 0 { times(&moved(add(*stands, moves)), &turn) } else { times(&at[*up], &times(&moved(add(sub(*stands, bones[*up].2), moves)), &turn)) });
        }
        let o = |i: usize| [at[i][3][0], at[i][3][1], at[i][3][2]];
        let mut p = vec![o(7), o(4), o(5), o(6), point(&at[6], [0.0, 1.6, 0.0])];
        for side in 0..2 {
            let s = 8 + side * 6;
            let x = if side == 0 { 1.0 } else { -1.0 };
            p.extend([o(s + 1), o(s + 2), o(s + 3), point(&at[s + 3], [FINGERS[0] * x, FINGERS[1], FINGERS[2]])]);
            // (the knee: ahead of the line from the hip to the foot, as far as the two bones make it)
            let (hip, to) = (o(s + 4), o(s + 5));
            let d = sub(to, hip);
            let far = len(d).clamp(0.1, LEG[0] + LEG[1]);
            let down = if len(d) > 1e-3 { unit(d) } else { [0.0, -1.0, 0.0] };
            let along = (LEG[0] * LEG[0] - LEG[1] * LEG[1] + far * far) / (2.0 * far);
            let ahead = way(&at[7], [0.0, 0.0, 1.0]);
            let ahead = unit(sub(ahead, mul(down, dot(ahead, down))));
            let knee = add(add(hip, mul(down, along)), mul(ahead, (LEG[0] * LEG[0] - along * along).max(0.0).sqrt()));
            let foot = add(hip, mul(down, far));
            p.extend([hip, knee, foot, add(foot, way(&at[s + 5], TOES))]);
        }
        m.frames.push(p);
    }
    Ok(m)
}

/// Where a bone is between its keys.
fn between(keys: &Keys, t: u32) -> (V3, Quat) {
    let next = keys.partition_point(|k| k.0 <= t);
    match (next.checked_sub(1).and_then(|i| keys.get(i)), keys.get(next)) {
        (Some(a), Some(b)) => {
            let k = (t - a.0) as f32 / (b.0 - a.0).max(1) as f32;
            let s = if a.2.iter().zip(&b.2).map(|(x, y)| x * y).sum::<f32>() < 0.0 { -1.0 } else { 1.0 };
            (mix(a.1, b.1, k), std::array::from_fn(|i| a.2[i] + (b.2[i] * s - a.2[i]) * k))
        }
        (Some(a), None) | (None, Some(a)) => (a.1, a.2),
        _ => ([0.0; 3], [0.0, 0.0, 0.0, 1.0]),
    }
}
