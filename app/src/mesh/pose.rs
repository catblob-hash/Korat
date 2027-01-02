//! The other ways a pose or a motion is told: points as JSON (OpenPose, DWPose, COCO, MediaPipe, AlphaPose, MMPose and
//! plain lists), arrays of NumPy (AMASS' and SMPL's turns, joints), markers (TRC, C3D), MikuMikuDance (`vmd`), and the
//! bones of a glTF or an FBX that has nothing else.

use serde_json::Value;

use super::math::*;
use super::motion::{self, Joint, Motion};
use super::{fbx, gltf, vmd, zip};

/// What of a file is read at most: more points than any of these say, and a wait.
const MOST: usize = 40_000_000;

pub fn read(b: &[u8], ext: &str) -> Result<Motion, String> {
    const NONE: &str = "里面没有动作";
    let text = || String::from_utf8_lossy(b);
    match b {
        _ if b.starts_with(b"glTF") || matches!(ext, "vrma" | "gltf") => gltf::rig(b, &|_| None, true)?.motion().ok_or_else(|| NONE.into()),
        _ if b.starts_with(b"Kaydara FBX") || ext == "fbx" => fbx::rig(b, &|_| None, true)?.motion().ok_or_else(|| NONE.into()),
        _ if b.starts_with(b"Vocaloid Motion Data") => vmd::read(b),
        _ if b.starts_with(b"\x93NUMPY") => arrays(&[("", b)]),
        _ if b.starts_with(b"PK\x03\x04") => {
            let files = zip::read(b)?;
            arrays(&files.iter().filter_map(|(n, b)| Some((n.strip_suffix(".npy")?, b.as_slice()))).collect::<Vec<_>>())
        }
        _ if ext == "c3d" => c3d(b),
        _ if ext == "trc" => trc(&text()),
        _ if matches!(b.iter().find(|c| !c.is_ascii_whitespace()), Some(b'{' | b'[')) => {
            let v: Value = serde_json::from_slice(b).map_err(|e| format!("JSON 读不懂：{e}"))?;
            json(&v, true).ok_or_else(|| "这个 JSON 里没有认得出的姿势".into())
        }
        _ => motion::parse(&text()),
    }
}

// ---------------------------------------------------------------- skeletons by how many points they have

type Pairs = &'static [(u8, u8)];

const COCO17: Pairs = &[(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)];
/// OpenPose's eighteen (COCO with a neck), which ControlNets take.
const OPEN18: Pairs = &[(1, 0), (1, 2), (2, 3), (3, 4), (1, 5), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13), (0, 14), (14, 16), (0, 15), (15, 17)];
const OPEN25: Pairs = &[(1, 0), (1, 2), (2, 3), (3, 4), (1, 5), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10), (10, 11), (8, 12), (12, 13), (13, 14), (0, 15), (15, 17), (0, 16), (16, 18), (14, 19), (19, 20), (14, 21), (11, 22), (22, 23), (11, 24)];
const HALPE26: Pairs = &[(0, 1), (0, 2), (1, 3), (2, 4), (17, 18), (18, 5), (18, 6), (5, 7), (7, 9), (6, 8), (8, 10), (18, 19), (19, 11), (19, 12), (11, 13), (13, 15), (12, 14), (14, 16), (15, 24), (15, 20), (20, 22), (16, 25), (16, 21), (21, 23)];
const MEDIA33: Pairs = &[
    (0, 2),
    (0, 5),
    (2, 7),
    (5, 8),
    (9, 10),
    (11, 12),
    (11, 13),
    (13, 15),
    (15, 17),
    (17, 19),
    (15, 19),
    (15, 21),
    (12, 14),
    (14, 16),
    (16, 18),
    (18, 20),
    (16, 20),
    (16, 22),
    (11, 23),
    (12, 24),
    (23, 24),
    (23, 25),
    (25, 27),
    (27, 29),
    (29, 31),
    (27, 31),
    (24, 26),
    (26, 28),
    (28, 30),
    (30, 32),
    (28, 32),
];
const HAND: Pairs = &[(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)];
/// H3.6M's seventeen in depth: hips, legs, back, head, arms.
const HUMAN17: Pairs = &[(0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6), (0, 7), (7, 8), (8, 9), (9, 10), (8, 11), (11, 12), (12, 13), (8, 14), (14, 15), (15, 16)];
/// What each of SMPL's joints hangs from.
/// SAM 3D Body's seventy, without the fingers: right ones 21–40 (five of four, the tip first) at the wrist 41, left ones 42–61 at 62, a neck last.
const MHR70: Pairs = &[
    (0, 1), (0, 2), (1, 3), (2, 4), (69, 0), (69, 5), (69, 6), (5, 7), (7, 62), (6, 8), (8, 41), (5, 9), (6, 10), (9, 10), (9, 11), (11, 13), (10, 12), (12, 14), (13, 17), (13, 15), (15, 16), (14, 20), (14, 18), (18, 19),
];
const SMPL: [u8; 24] = [0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21];

/// The joints of a body of so many points: which bones, which side each is on, which are small, whether it is a whole
/// body.
struct Kind {
    pairs: Vec<[usize; 2]>,
    left: Vec<usize>,
    right: Vec<usize>,
    small: std::ops::Range<usize>,
    body: bool,
}

fn kind(n: usize, deep: bool) -> Option<Kind> {
    let of = |p: Pairs, from: usize| p.iter().map(|(a, b)| [*a as usize + from, *b as usize + from]).collect::<Vec<_>>();
    let plain = |p: Pairs, left: &[usize], right: &[usize]| Kind { pairs: of(p, 0), left: left.to_vec(), right: right.to_vec(), small: 0..0, body: true };
    const COCO_LEFT: &[usize] = &[1, 3, 5, 7, 9, 11, 13, 15];
    const COCO_RIGHT: &[usize] = &[2, 4, 6, 8, 10, 12, 14, 16];
    // (feet, a face and two hands after a body of `n`)
    let whole = |mut k: Kind, feet: usize, face: usize, ankles: [usize; 2], wrists: [usize; 2]| {
        let n = feet + if feet == face { 0 } else { 6 };
        if feet != face {
            for (i, a) in ankles.into_iter().enumerate() {
                let f = feet + i * 3;
                k.pairs.extend([[a, f], [f, f + 1], [a, f + 2]]);
                [&mut k.left, &mut k.right][i].extend(f..f + 3);
            }
        }
        for (i, w) in wrists.into_iter().enumerate() {
            let h = n + 68 + i * 21;
            k.pairs.push([w, h]);
            k.pairs.extend(of(HAND, h));
            [&mut k.left, &mut k.right][i].extend(h..h + 21);
        }
        k.small = n..n + 110;
        k
    };
    Some(match n {
        17 if deep => plain(HUMAN17, &[4, 5, 6, 11, 12, 13], &[1, 2, 3, 14, 15, 16]),
        17 => plain(COCO17, COCO_LEFT, COCO_RIGHT),
        18 => plain(OPEN18, &[5, 6, 7, 11, 12, 13, 15, 17], &[2, 3, 4, 8, 9, 10, 14, 16]),
        25 => plain(OPEN25, &[5, 6, 7, 12, 13, 14, 16, 18, 19, 20, 21], &[2, 3, 4, 9, 10, 11, 15, 17, 22, 23, 24]),
        26 => plain(HALPE26, &[1, 3, 5, 7, 9, 11, 13, 15, 20, 22, 24], &[2, 4, 6, 8, 10, 12, 14, 16, 21, 23, 25]),
        33 => plain(MEDIA33, &(0..33).filter(|i| (1..=3).contains(i) || (*i > 6 && i % 2 == 1)).collect::<Vec<_>>(), &(0..33).filter(|i| (4..=6).contains(i) || (*i > 6 && i % 2 == 0)).collect::<Vec<_>>()),
        21 => Kind { pairs: of(HAND, 0), left: Vec::new(), right: Vec::new(), small: 0..21, body: false },
        70 if deep => {
            let fingers = |k: &mut Kind, wrist: usize, first: usize| {
                for f in 0..5 {
                    let tip = first + f * 4;
                    k.pairs.extend([[wrist, tip + 3], [tip + 3, tip + 2], [tip + 2, tip + 1], [tip + 1, tip]]);
                }
            };
            let mut k = plain(MHR70, &[1, 3, 5, 7, 9, 11, 13, 15, 16, 17, 62, 63, 65, 67], &[2, 4, 6, 8, 10, 12, 14, 18, 19, 20, 41, 64, 66, 68]);
            (fingers(&mut k, 41, 21), fingers(&mut k, 62, 42));
            (k.left.extend(42..62), k.right.extend(21..41));
            k.small = 21..69;
            k
        }
        68 | 70 | 468 | 478 => Kind { pairs: Vec::new(), left: Vec::new(), right: Vec::new(), small: 0..n, body: false },
        // (COCO's whole body: feet, a face, two hands; DWPose's has a neck and OpenPose's order)
        133 => whole(plain(COCO17, COCO_LEFT, COCO_RIGHT), 17, 23, [15, 16], [9, 10]),
        134 => whole(plain(OPEN18, &[5, 6, 7, 11, 12, 13, 15, 17], &[2, 3, 4, 8, 9, 10, 14, 16]), 18, 24, [13, 10], [7, 4]),
        // (Halpe's: its feet are of its twenty-six)
        136 => whole(plain(HALPE26, &[1, 3, 5, 7, 9, 11, 13, 15, 20, 22, 24], &[2, 4, 6, 8, 10, 12, 14, 16, 21, 23, 25]), 26, 26, [0, 0], [9, 10]),
        22 | 24 | 52 | 55 | 127 | 144 => {
            let body = if n == 24 { 24 } else { 22 };
            let mut k = Kind { pairs: (1..body).map(|i| [SMPL[i] as usize, i]).collect(), left: vec![1, 4, 7, 10, 13, 16, 18, 20, 22], right: vec![2, 5, 8, 11, 14, 17, 19, 21, 23], small: 0..0, body: true };
            (k.left, k.right) = (k.left.into_iter().filter(|i| *i < body).collect(), k.right.into_iter().filter(|i| *i < body).collect());
            // (fingers: SMPL-H's right after the body, SMPL-X's after a jaw and two eyes)
            let from = match n {
                52 => 22,
                55.. => 25,
                _ => n,
            };
            if from < n {
                for (side, wrist) in [(0, 20), (1, 21)] {
                    for f in 0..5 {
                        let a = from + side * 15 + f * 3;
                        k.pairs.extend([[wrist, a], [a, a + 1], [a + 1, a + 2]]);
                    }
                    [&mut k.left, &mut k.right][side].extend(from + side * 15..from + side * 15 + 15);
                }
                k.small = 22..n;
            }
            k
        }
        _ => return None,
    })
}

/// A motion of people whose joints are points; what is not seen is not a number.
fn of_points(frames: Vec<Vec<Vec<V3>>>, flat: bool, step: f64) -> Option<Motion> {
    let people = frames.iter().map(Vec::len).max().filter(|n| (1..=512).contains(n))?;
    let n = frames.iter().flatten().map(Vec::len).max().filter(|n| *n > 0)?;
    if people.checked_mul(n)?.checked_mul(frames.len())? > MOST {
        return None;
    }
    let mut m = Motion { step, flat, people, ..Motion::default() };
    let k = kind(n, !flat);
    m.floor = !flat && k.as_ref().is_some_and(|k| k.body);
    for p in 0..people {
        m.joints.extend((0..n).map(|i| {
            let side = k.as_ref().map_or(0, |k| if k.left.contains(&i) { 1 } else { u8::from(k.right.contains(&i)) * 2 });
            Joint { side, small: k.as_ref().is_some_and(|k| k.small.contains(&i)), ..Joint::default() }
        }));
        m.bones.extend(k.iter().flat_map(|k| &k.pairs).map(|b| b.map(|i| i + p * n)));
    }
    m.frames = frames
        .into_iter()
        .map(|f| {
            let mut all = vec![[f32::NAN; 3]; people * n];
            f.iter().enumerate().for_each(|(p, one)| all[p * n..p * n + one.len()].copy_from_slice(one));
            all
        })
        .collect();
    if !flat && m.floor {
        upright(&mut m.frames, n);
    }
    Some(m)
}

/// Turned so that its head is over its feet: cameras have down as Y, laboratories up as Z.
fn upright(frames: &mut [Vec<V3>], n: usize) {
    let (head, feet): (&[usize], [usize; 2]) = match n {
        17 => (&[10, 9], [3, 6]),
        25 | 18 => (&[0], [10, 13]),
        26 | 136 => (&[17, 0], [15, 16]),
        33 => (&[0], [27, 28]),
        133 => (&[0], [15, 16]),
        70 => (&[69, 0], [13, 14]),
        _ => (&[15], [7, 8]),
    };
    let mut up = [0.0f32; 3];
    for f in frames.iter().step_by((frames.len() / 100).max(1)) {
        let get = |i: usize| f.get(i).copied().filter(|p| p[0].is_finite());
        let (Some(h), Some(a), Some(b)) = (head.iter().find_map(|i| get(*i)), get(feet[0]), get(feet[1])) else { continue };
        up = add(up, unit(sub(h, mul(add(a, b), 0.5))));
    }
    let axis = (0..3).max_by(|a, b| up[*a].abs().total_cmp(&up[*b].abs())).unwrap_or(1);
    let turn: fn(V3) -> V3 = match (axis, up[axis] > 0.0) {
        (1, false) => |p| [p[0], -p[1], -p[2]],
        (2, true) => |p| [p[0], p[2], -p[1]],
        (2, false) => |p| [p[0], -p[2], p[1]],
        _ => return,
    };
    frames.iter_mut().flatten().for_each(|p| *p = turn(*p));
}

// ---------------------------------------------------------------- JSON

/// A person's points: across, down (or up), deep, how sure (0: not seen).
type Points = Vec<[f32; 4]>;

/// What a JSON value has of poses. `sure`: it is known to be one, so that plain lists of numbers count.
pub fn json(v: &Value, sure: bool) -> Option<Motion> {
    let mut frames: Vec<Vec<Points>> = Vec::new();
    let mut deep = false;
    // (a picture after the other: OpenPose's files as one list, a video's results)
    if let Some(p) = people(v, sure, &mut deep) {
        frames.push(p);
    } else if let Some(all) = series(v) {
        for f in all {
            frames.push(people(f, sure, &mut deep).unwrap_or_default());
        }
        if frames.iter().all(Vec::is_empty) {
            frames.clear();
        }
    }
    if frames.is_empty() {
        frames = annotated(v, &mut deep)?;
    }
    let step = ["fps", "frame_rate", "frameRate"].iter().find_map(|k| v[*k].as_f64()).filter(|f| *f > 0.0).map_or(motion::RATE, |f| 1.0 / f);
    // (a depth that is told but says nothing)
    let deep = deep && frames.iter().flatten().flatten().any(|p| p[2].abs() > 1e-6);
    let of = |p: &[f32; 4]| if p[3] > 0.05 && (p[0], p[1]) != (0.0, 0.0) { [p[0], p[1], if deep { p[2] } else { 0.0 }] } else { [f32::NAN; 3] };
    of_points(frames.iter().map(|f| f.iter().map(|p| p.iter().map(of).collect()).collect()).collect(), !deep, step)
}

/// The lists a value may have its frames in.
fn series(v: &Value) -> Option<&Vec<Value>> {
    match v {
        Value::Array(a) => Some(a),
        Value::Object(_) => ["frames", "instance_info", "poses", "results", "predictions", "data", "pose_data", "sequence"].iter().find_map(|k| v[*k].as_array()),
        _ => None,
    }
    .filter(|a| !a.is_empty() && a.len() < 1_000_000)
}

/// Everybody in one picture (none: this is not one).
fn people(v: &Value, sure: bool, deep: &mut bool) -> Option<Vec<Points>> {
    if let Some(o) = v.as_object() {
        if let Some(all) = o.get("people").and_then(Value::as_array) {
            return Some(all.iter().filter_map(|p| person(p, deep)).collect());
        }
        for k in ["instances", "persons", "poses", "detections", "skeletons"] {
            if let Some(all) = o.get(k).and_then(Value::as_array).filter(|a| !a.is_empty()) {
                let found: Vec<Points> = all.iter().filter_map(|p| person(p, deep)).collect();
                if !found.is_empty() {
                    return Some(found);
                }
            }
        }
        // (MediaPipe: one list for each person, in metres where it says "world")
        for k in ["worldLandmarks", "world_landmarks", "pose_world_landmarks", "poseWorldLandmarks", "landmarks", "pose_landmarks", "poseLandmarks", "hand_landmarks", "handLandmarks", "multi_hand_landmarks", "face_landmarks", "faceLandmarks"] {
            let Some(l) = o.get(k).map(|l| l.get("landmark").or(l.get("landmarks")).unwrap_or(l)) else { continue };
            *deep |= k.to_ascii_lowercase().contains("world");
            if let Some(p) = points(l, true) {
                return Some(vec![p]);
            }
            let all: Vec<Points> = l.as_array().into_iter().flatten().filter_map(|l| points(l.get("landmark").or(l.get("landmarks")).unwrap_or(l), true)).collect();
            if !all.is_empty() {
                return Some(all);
            }
        }
        // (one that says which picture it is of is one of many)
        if ["image_id", "image", "frame_id", "frame"].iter().all(|k| !o.contains_key(*k)) {
            return person(v, deep).map(|p| vec![p]);
        }
        return None;
    }
    if !sure {
        // (a plain list only where it cannot be much else: so many points, each with how sure it is)
        let p = points(v, false)?;
        let told = v.as_array()?.iter().all(|p| p.as_array().is_some_and(|a| a.len() == 3) || p.is_object());
        return (kind(p.len(), false).is_some() && told && p.iter().all(|p| (0.0..=1.0).contains(&p[3]))).then(|| vec![p]);
    }
    if let Some(p) = points(v, true) {
        let has_depth = v[0].as_array().is_some_and(|a| a.len() == 3 && kind(p.len(), true).is_some()) && !unsure(v);
        *deep |= has_depth;
        return Some(vec![if has_depth { all_seen(p) } else { p }]);
    }
    let all: Vec<Points> = v.as_array()?.iter().map(|p| points(p, true).or_else(|| person(p, deep))).collect::<Option<_>>()?;
    (!all.is_empty()).then_some(all)
}

/// Whether the third number of a list's points is how sure each is, not how deep.
fn unsure(v: &Value) -> bool {
    v.as_array().is_some_and(|a| a.iter().all(|p| p[2].as_f64().is_some_and(|c| (0.0..=1.0).contains(&c))) && a.iter().any(|p| p[0].as_f64().is_some_and(|x| x > 2.0)))
}

fn all_seen(mut p: Points) -> Points {
    p.iter_mut().for_each(|p| p[3] = 1.0);
    p
}

/// One person: OpenPose's parts together, or one list of points under any of its names.
fn person(v: &Value, deep: &mut bool) -> Option<Points> {
    let part = |k: &str| v.get(k).filter(|v| !v.is_null()).and_then(|v| points(v, true));
    // (four numbers a point: across, down, deep, how sure)
    if let Some(a) = v["pose_keypoints_3d"].as_array().filter(|a| a.len() >= 60 && a.len().is_multiple_of(4)) {
        *deep = true;
        let n = |v: &Value| v.as_f64().unwrap_or(0.0) as f32;
        return Some(a.chunks_exact(4).map(|c| [n(&c[0]), n(&c[1]), n(&c[2]), n(&c[3])]).collect());
    }
    if v.get("pose_keypoints_2d").is_some() {
        let body = part("pose_keypoints_2d").unwrap_or_default();
        let (face, left, right) = (part("face_keypoints_2d"), part("hand_left_keypoints_2d"), part("hand_right_keypoints_2d"));
        let any = |p: &Option<Points>| p.as_ref().is_some_and(|p| p.iter().any(|p| p[3] > 0.05 && p[0] != 0.0));
        if !(any(&face) || any(&left) || any(&right)) {
            return (!body.is_empty()).then_some(body);
        }
        // (as the 134 that have all of it: eighteen, six of the feet, a face and two hands)
        let mut all = vec![[0.0; 4]; 134];
        let from25 = [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24];
        for (i, p) in all.iter_mut().take(24).enumerate() {
            let k = if body.len() == 25 { from25[i] } else { i };
            *p = body.get(k).copied().unwrap_or_default();
        }
        for (from, most, part) in [(24, 68, face), (92, 21, left), (113, 21, right)] {
            part.into_iter().flatten().take(most).enumerate().for_each(|(i, p)| all[from + i] = p);
        }
        return Some(all);
    }
    if let Some(k) = v.get("keypoints_3d").or(v.get("joints_3d")).or(v.get("joints3d")).and_then(|v| points(v, true)) {
        *deep = true;
        return Some(all_seen(k));
    }
    let k = ["keypoints", "pose_keypoints", "keypoints_2d", "landmarks", "joints", "keypoint", "kpts", "bodyParts"].iter().find_map(|k| v.get(*k))?;
    let mut p = points(k, true)?;
    // (how sure each is, in a list of its own)
    if let Some(s) = ["keypoint_scores", "scores", "keypoints_scores", "confidences", "keypoint_visible"].iter().find_map(|k| v[*k].as_array()).filter(|s| s.len() == p.len()) {
        p.iter_mut().zip(s).for_each(|(p, s)| p[3] = s.as_f64().unwrap_or(0.0) as f32);
    }
    Some(p)
}

/// A list of points, however it is written. `any`: of any length, else one of a skeleton known.
fn points(v: &Value, any: bool) -> Option<Points> {
    let a = v.as_array().filter(|a| !a.is_empty() && a.len() < 100_000)?;
    let n = |v: &Value| v.as_f64().map(|v| v as f32);
    if a[0].is_object() {
        return a
            .iter()
            .map(|p| {
                let of = p.get("position").or(p.get("point")).filter(|v| v.is_object()).unwrap_or(p);
                let sure = ["score", "confidence", "visibility", "conf", "c", "v"].iter().find_map(|k| n(&p[*k])).unwrap_or(1.0);
                Some([n(&of["x"])?, n(&of["y"])?, n(&of["z"]).unwrap_or(0.0), sure])
            })
            .collect();
    }
    if a[0].is_array() || (a[0].is_null() && any) {
        return a
            .iter()
            .map(|p| {
                if p.is_null() {
                    return Some([0.0; 4]);
                }
                let p = p.as_array().filter(|p| (2..=4).contains(&p.len()))?;
                let at = |i: usize| p.get(i).map_or(Some(0.0), n);
                Some(match p.len() {
                    2 => [at(0)?, at(1)?, 0.0, 1.0],
                    // (deep, or how sure: which one is told by who asks)
                    3 => [at(0)?, at(1)?, at(2)?, if any && !(0.0..=1.0).contains(&at(2)?) { 1.0 } else { at(2)? }],
                    _ => [at(0)?, at(1)?, at(2)?, at(3)?],
                })
            })
            .collect();
    }
    // (all numbers in a row: three a point, or two)
    let flat: Vec<f32> = a.iter().map(n).collect::<Option<_>>()?;
    let of = |k: usize| flat.len().is_multiple_of(k).then_some(flat.len() / k).filter(|c| kind(*c, false).is_some());
    let k = match (of(3), of(2)) {
        (Some(_), _) => 3,
        (None, Some(_)) => 2,
        _ if any && flat.len().is_multiple_of(3) => 3,
        _ if any && flat.len().is_multiple_of(2) => 2,
        _ => return None,
    };
    Some(flat.chunks_exact(k).map(|c| [c[0], c[1], 0.0, if k == 3 { c[2] } else { 1.0 }]).collect())
}

/// COCO's annotations and AlphaPose's results: each person with the picture it is in.
fn annotated(v: &Value, deep: &mut bool) -> Option<Vec<Vec<Points>>> {
    let all = v.as_array().or_else(|| v["annotations"].as_array())?;
    let mut names: Vec<String> = Vec::new();
    let mut frames: Vec<Vec<Points>> = Vec::new();
    for a in all {
        let of = ["image_id", "image", "frame_id", "frame"].iter().map(|k| &a[*k]).find(|v| !v.is_null()).map(Value::to_string).unwrap_or_default();
        let Some(p) = person(a, deep) else { continue };
        // (they come together, mostly: the last one first)
        let at = names.iter().rposition(|n| *n == of).unwrap_or_else(|| {
            names.push(of);
            frames.push(Vec::new());
            names.len() - 1
        });
        frames[at].push(p);
        if names.len() > 20_000 {
            return None;
        }
    }
    (!frames.is_empty()).then_some(frames)
}

// ---------------------------------------------------------------- NumPy

/// An array: its shape and its numbers.
pub struct Array {
    pub shape: Vec<usize>,
    pub kind: String,
    from: usize,
    turned: bool,
}

/// What an `.npy` says of itself.
pub fn array(b: &[u8]) -> Option<Array> {
    if !b.starts_with(b"\x93NUMPY") {
        return None;
    }
    let (size, from): (usize, usize) = if *b.get(6)? == 1 { (u16::from_le_bytes([*b.get(8)?, *b.get(9)?]) as usize, 10) } else { (u32::from_le_bytes(b.get(8..12)?.try_into().ok()?) as usize, 12) };
    let head = String::from_utf8_lossy(b.get(from..from.checked_add(size)?)?).into_owned();
    let after = |k: &str| head.split_once(k).map(|(_, r)| r.trim_start_matches([' ', ':']));
    let kind = after("'descr'")?.trim_start_matches('\'').split('\'').next()?.to_owned();
    let shape = after("'shape'")?.trim_start_matches('(').split(')').next()?.split(',').filter(|s| !s.trim().is_empty()).map(|s| s.trim().trim_end_matches('L').parse().ok()).collect::<Option<Vec<usize>>>()?;
    Some(Array { shape, kind, from: from + size, turned: after("'fortran_order'")?.starts_with("True") })
}

impl Array {
    fn numbers(&self, b: &[u8]) -> Option<Vec<f32>> {
        let n = self.shape.iter().try_fold(1usize, |a, s| a.checked_mul(*s)).filter(|n| *n <= MOST)?;
        let (big, k) = (self.kind.starts_with('>'), self.kind.trim_start_matches(['<', '>', '|', '=']));
        let size: usize = k.get(1..)?.parse().ok().filter(|s| (1..=8).contains(s))?;
        let data = b.get(self.from..self.from.checked_add(n * size)?)?;
        let one = |c: &[u8]| -> Option<f32> {
            let mut w = [0u8; 8];
            c.iter().enumerate().for_each(|(i, v)| w[if big { size - 1 - i } else { i }] = *v);
            let v = u64::from_le_bytes(w);
            Some(match (k.as_bytes()[0], size) {
                (b'f', 4) => f32::from_bits(v as u32),
                (b'f', 8) => f64::from_bits(v) as f32,
                (b'f', 2) => half(v as u16),
                (b'i', _) => ((v << (64 - size * 8)) as i64 >> (64 - size * 8)) as f32,
                (b'u' | b'b', _) => v as f32,
                _ => return None,
            })
        };
        let v: Vec<f32> = data.chunks_exact(size).map(one).collect::<Option<_>>()?;
        if !self.turned || self.shape.len() < 2 {
            return Some(v);
        }
        // (the first number moves fastest)
        let mut out = Vec::with_capacity(n);
        let mut at = vec![0usize; self.shape.len()];
        for _ in 0..n {
            let (mut i, mut step) = (0, 1);
            for (a, s) in at.iter().zip(&self.shape) {
                i += a * step;
                step *= s;
            }
            out.push(v[i]);
            for d in (0..at.len()).rev() {
                at[d] += 1;
                if at[d] < self.shape[d] {
                    break;
                }
                at[d] = 0;
            }
        }
        Some(out)
    }
}

pub fn half(v: u16) -> f32 {
    let (s, e, m) = (if v >> 15 == 1 { -1.0 } else { 1.0 }, i32::from(v >> 10 & 31), f32::from(v & 1023));
    s * match e {
        0 => m * 2f32.powi(-24),
        31 => {
            if m == 0.0 {
                f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    }
}

/// The arrays a file of NumPy's has, by name: turns of SMPL's joints, or places of joints.
fn arrays(files: &[(&str, &[u8])]) -> Result<Motion, String> {
    const NONE: &str = "里面没有认得出的动作：要关节的位置（帧 × 关节 × 3）或 SMPL 的转动";
    let get = |names: &[&str]| -> Option<(Vec<usize>, Vec<f32>)> {
        let (_, b) = names.iter().find_map(|n| files.iter().find(|(f, _)| f == n))?;
        let a = array(b)?;
        Some((a.shape.clone(), a.numbers(b)?))
    };
    let number = |names: &[&str]| get(names).and_then(|(_, v)| v.first().copied()).filter(|v| v.is_finite() && *v > 0.0);
    let step = number(&["mocap_framerate", "mocap_frame_rate", "fps", "frame_rate"]).map_or(motion::RATE, |f| 1.0 / f64::from(f));
    // (AMASS: all turns in one; others: the root's apart)
    let turns = get(&["poses", "smpl_poses", "full_pose", "pose"]).filter(|(s, _)| s.iter().skip(1).product::<usize>() >= 66).or_else(|| {
        let ((s, root), (_, body)) = (get(&["root_orient", "global_orient", "smpl_global_orient"])?, get(&["pose_body", "body_pose", "smpl_body_pose"])?);
        let n = *s.first()?;
        let hands = get(&["pose_hand", "hand_pose"]).map(|(_, v)| v).filter(|v| n > 0 && v.len() == n * 90);
        let wide = body.len().checked_div(n)?;
        let mut all = Vec::new();
        for i in 0..n {
            all.extend(root.get(i * 3..i * 3 + 3)?);
            // (SMPL's body has two hands without fingers after the twenty-one)
            all.extend(body.get(i * wide..i * wide + wide.min(63))?);
            all.extend(hands.iter().flat_map(|h| &h[i * 90..i * 90 + 90]));
        }
        Some((vec![n, all.len().checked_div(n)?], all))
    });
    if let Some((shape, v)) = turns {
        let n = shape.first().copied().unwrap_or(0);
        let trans = get(&["trans", "transl", "smpl_trans", "translation"]).map(|(_, v)| v).unwrap_or_default();
        return smpl(&v, n, &trans, step).ok_or_else(|| NONE.into());
    }
    // (joints: the one that is of a skeleton known, by its name first)
    const NAMES: &[&str] = &["joints", "joints_3d", "joints3d", "keypoints_3d", "keypoints", "motion", "motions", "positions", "kpts", "arr_0", ""];
    let mut order: Vec<&str> = NAMES.to_vec();
    order.extend(files.iter().map(|(n, _)| *n).filter(|n| !NAMES.contains(n)));
    for name in order {
        let Some((shape, v)) = get(&[name]) else { continue };
        // (frames, people, joints, numbers; ones where a number is missing)
        let s: Vec<usize> = match shape.as_slice() {
            [j, c] => vec![1, 1, *j, *c],
            [t, j, c] => vec![*t, 1, *j, *c],
            [t, p, j, c] => vec![*t, *p, *j, *c],
            _ => continue,
        };
        // (joints and numbers the other way round: MDM's 22 × 3 × frames)
        let (s, v) = if matches!(shape.as_slice(), [22 | 24, 3, t] if *t > 4) {
            let (j, t) = (shape[0], shape[2]);
            let v = (0..t).flat_map(|f| (0..j * 3).map(move |k| k * t + f)).map(|i| v[i]).collect();
            (vec![t, 1, j, 3], v)
        } else {
            (s, v)
        };
        if !(2..=4).contains(&s[3]) || v.is_empty() || (kind(s[2], true).is_none() && !["joints", "joints_3d", "keypoints_3d", "keypoints", "positions"].contains(&name)) {
            continue;
        }
        let (j, c) = (s[2], s[3]);
        // (the third: how sure, where all of them are 0 to 1 and the others are pixels)
        let flat = c == 2 || (c == 3 && v.chunks_exact(3).all(|p| (0.0..=1.0).contains(&p[2])) && v.chunks_exact(3).any(|p| p[0] > 3.0));
        let one = |p: &[f32]| if flat && c == 3 && p[2] <= 0.05 { [f32::NAN; 3] } else { [p[0], p[1], if flat { 0.0 } else { p[2] }] };
        let frames = v.chunks_exact(s[1].max(1) * j * c).map(|f| f.chunks_exact(j * c).map(|p| p.chunks_exact(c).map(one).collect()).collect()).collect();
        if let Some(m) = of_points(frames, flat, step) {
            return Ok(m);
        }
    }
    Err(NONE.into())
}

/// Where SMPL's joints are in a body as most are, arms out (metres).
const STANDS: [V3; 24] = [
    [-0.002, -0.223, 0.028],
    [0.068, -0.315, 0.021],
    [-0.070, -0.314, 0.024],
    [-0.004, -0.114, 0.002],
    [0.102, -0.690, 0.017],
    [-0.108, -0.696, 0.015],
    [0.001, 0.021, 0.003],
    [0.088, -1.088, -0.027],
    [-0.092, -1.095, -0.027],
    [0.003, 0.074, 0.028],
    [0.115, -1.144, 0.093],
    [-0.117, -1.143, 0.096],
    [0.000, 0.288, -0.015],
    [0.082, 0.196, -0.006],
    [-0.079, 0.193, -0.011],
    [0.005, 0.353, 0.037],
    [0.172, 0.226, -0.015],
    [-0.175, 0.225, -0.020],
    [0.432, 0.213, -0.042],
    [-0.429, 0.212, -0.041],
    [0.681, 0.222, -0.044],
    [-0.684, 0.220, -0.047],
    [0.765, 0.214, -0.059],
    [-0.769, 0.213, -0.057],
];

/// A body from its joints' turns (three numbers each: about which way, how far).
fn smpl(v: &[f32], n: usize, trans: &[f32], step: f64) -> Option<Motion> {
    let wide = v.len().checked_div(n)?;
    let joints = match wide / 3 {
        22 => 22,
        24 => 24,
        52.. => 52,
        _ => return None,
    };
    // (SMPL-X has a jaw and two eyes before its fingers)
    let of = |j: usize| if wide / 3 >= 55 && j >= 22 { j + 3 } else { j };
    let up = |j: usize| -> usize {
        match j {
            0..22 => SMPL[j] as usize,
            _ if joints == 24 => SMPL[j] as usize,
            _ if (j - 22) % 3 == 0 => {
                if j < 37 {
                    20
                } else {
                    21
                }
            }
            _ => j - 1,
        }
    };
    let place = |j: usize| -> V3 {
        if j < 22 || joints == 24 {
            return STANDS[j];
        }
        // (index, middle, little, ring, thumb; three joints each)
        let (left, k) = (j < 37, (j - 22) % 15);
        let (f, along) = (k / 3, (k % 3) as f32);
        let (out, fore) = [(0.100, 0.028), (0.103, 0.002), (0.082, -0.040), (0.094, -0.020), (0.035, 0.045)][f];
        let wrist = STANDS[if left { 20 } else { 21 }];
        let far = if f == 4 { [0.030, 0.022] } else { [0.026, 0.0] };
        let x = out + far[0] * along;
        add(wrist, [if left { x } else { -x }, -0.008, fore + far[1] * along])
    };
    let mut frames = Vec::with_capacity(n);
    for t in 0..n {
        let mut at: Vec<M4> = Vec::with_capacity(joints);
        for j in 0..joints {
            let r = v.get(t * wide + of(j) * 3..t * wide + of(j) * 3 + 3)?;
            let r = [r[0], r[1], r[2]];
            let a = len(r);
            let half = (a / 2.0).sin() / a.max(1e-9);
            let turn = turned([r[0] * half, r[1] * half, r[2] * half, (a / 2.0).cos()]);
            let m = if j == 0 {
                let t = trans.get(t * 3..t * 3 + 3).map_or([0.0; 3], |t| [t[0], t[1], t[2]]);
                times(&moved(add(place(0), t)), &turn)
            } else {
                times(&at[up(j)], &times(&moved(sub(place(j), place(up(j)))), &turn))
            };
            at.push(m);
        }
        frames.push(vec![at.iter().map(|m| [m[3][0], m[3][1], m[3][2]]).collect::<Vec<V3>>()]);
    }
    of_points(frames, false, step)
}

// ---------------------------------------------------------------- markers

/// TRC (OpenSim, Motion Analysis): a table with each marker's place, frame by frame.
fn trc(text: &str) -> Result<Motion, String> {
    const BAD: &str = "TRC 读不懂";
    let lines: Vec<&str> = text.lines().collect();
    let at = lines.iter().position(|l| l.starts_with("Frame#")).ok_or(BAD)?;
    let said: Vec<&str> = lines.get(at.wrapping_sub(2)).unwrap_or(&"").split_ascii_whitespace().collect();
    let values: Vec<&str> = lines.get(at.wrapping_sub(1)).unwrap_or(&"").split_ascii_whitespace().collect();
    let of = |k: &str| said.iter().position(|s| *s == k).and_then(|i| values.get(i)).copied();
    let step = of("DataRate").and_then(|v| v.parse::<f64>().ok()).filter(|v| *v > 0.0).map_or(motion::RATE, |r| 1.0 / r);
    let names: Vec<&str> = lines[at].split('\t').skip(2).map(str::trim).filter(|n| !n.is_empty()).collect();
    let frames = lines[at + 1..].iter().filter(|l| l.trim_start().starts_with(|c: char| c.is_ascii_digit())).map(|l| {
        let v: Vec<f32> = l.split('\t').skip(2).map(|x| x.trim().parse().unwrap_or(f32::NAN)).collect();
        v.chunks_exact(3).take(names.len()).map(|c| [c[0], c[1], c[2]]).collect()
    });
    markers(names.iter().map(|n| (*n).to_owned()).collect(), frames.collect(), step).ok_or_else(|| BAD.into())
}

/// C3D: places of markers, whole or as numbers of a scale.
fn c3d(b: &[u8]) -> Result<Motion, String> {
    const BAD: &str = "C3D 读不懂";
    let n16 = |at: usize| b.get(at..at + 2).map(|v| u16::from_le_bytes([v[0], v[1]]));
    let float = |at: usize| b.get(at..at + 4).map(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]]));
    let read = || -> Option<Motion> {
        let (params, magic) = (*b.first()?, *b.get(1)?);
        // (made on an Intel: the others are gone)
        if magic != 0x50 || *b.get((params as usize).checked_sub(1)? * 512 + 3)? != 84 {
            return None;
        }
        let (count, analog) = (n16(2)? as usize, n16(4)? as usize);
        let frames = (n16(8)? as usize + 1).checked_sub(n16(6)? as usize)?;
        let (scale, from, rate) = (float(12)?, (n16(16)? as usize).checked_sub(1)? * 512, f64::from(float(20)?));
        let size = if scale < 0.0 { 4 } else { 2 };
        let each = (count * 4 + analog) * size;
        let frames = frames.min((b.len().checked_sub(from)?).checked_div(each)?);
        let get = |at: usize| if size == 4 { float(at).unwrap_or(f32::NAN) } else { f32::from(n16(at).unwrap_or(0) as i16) * scale };
        let all = (0..frames)
            .map(|f| {
                (0..count)
                    .map(|m| {
                        let at = from + f * each + m * 4 * size;
                        // (one below nothing: not seen)
                        let seen = if size == 4 { get(at + 12) >= 0.0 } else { n16(at + 6).unwrap_or(0) as i16 >= 0 };
                        if seen { [0, 1, 2].map(|k| get(at + k * size)) } else { [f32::NAN; 3] }
                    })
                    .collect()
            })
            .collect();
        markers(vec![String::new(); count], all, if rate > 0.0 { 1.0 / rate } else { motion::RATE })
    };
    read().ok_or_else(|| BAD.into())
}

/// Points with no bones between them; up is where they spread least over the ground.
fn markers(names: Vec<String>, mut frames: Vec<Vec<V3>>, step: f64) -> Option<Motion> {
    if names.is_empty() || frames.is_empty() || names.len().checked_mul(frames.len())? > MOST {
        return None;
    }
    let all = Bounds::of(frames.iter().flatten().filter(|p| p.iter().all(|v| v.is_finite())));
    // (a body's markers begin at the floor of one axis: laboratories have Z up)
    if all.lo[2] > -0.05 * all.size()[2] && all.lo[1] < -0.05 * all.size()[1] {
        frames.iter_mut().flatten().for_each(|p| *p = [p[0], p[2], -p[1]]);
    }
    Some(Motion { joints: names.iter().map(|n| Joint::named(n)).collect(), frames, step, floor: true, people: 0, ..Motion::default() })
}
