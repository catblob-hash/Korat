//! What makes a mesh move, apart from the mesh: a skeleton, how the vertices hang from it, and its movements as they were keyed. It is of one
//! mesh and nothing without that: it says for every vertex which bones pull at it. The mesh it goes with stands as it was bound, so that both
//! together are what the file had, key by key, and not a picture of it every so often.

use super::math::*;
use super::rig::{self, Rig};
use super::{Part, Scene};

/// A place, a turn and a size.
pub type Stand = (V3, Quat, V3);

#[derive(Clone, Debug, PartialEq)]
pub struct Bone {
    pub name: String,
    pub up: Option<usize>,
    /// How it stands in the one it hangs from.
    pub rest: Stand,
}

/// How a part of the mesh hangs from the bones.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Hang {
    /// Which of the skins.
    pub skin: usize,
    /// Those that pull at vertex `i`, by their number in the skin, and how much: `pulls[from[i]..from[i + 1]]`.
    pub from: Vec<u32>,
    pub pulls: Vec<(u32, f32)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum What {
    Move,
    Turn,
    Size,
}

/// What is between two keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Way {
    Step,
    Linear,
    /// Each value between its two slopes.
    Cubic,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Track {
    pub bone: usize,
    pub what: What,
    pub way: Way,
    pub times: Vec<f32>,
    /// (a move and a size have three numbers, the fourth is nothing)
    pub values: Vec<[f32; 4]>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Clip {
    pub name: String,
    pub tracks: Vec<Track>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Bones {
    pub bones: Vec<Bone>,
    /// The bones of each skin, and what brings a vertex of the mesh into each one's own space.
    pub skins: Vec<Vec<(usize, M4)>>,
    /// For each part of the mesh (none: nothing moves it).
    pub hangs: Vec<Option<Hang>>,
    pub clips: Vec<Clip>,
}

pub fn matrix((t, r, s): &Stand) -> M4 {
    times(&times(&moved(*t), &turned(*r)), &scaled(*s))
}

/// A matrix as a place, a turn and a size (one that leans has no such thing: the nearest).
pub fn stand(m: &M4) -> Stand {
    let col = |i: usize| [m[i][0], m[i][1], m[i][2]];
    let mut s = [len(col(0)), len(col(1)), len(col(2))];
    if det(m) < 0.0 {
        s[0] = -s[0];
    }
    let c: [V3; 3] = std::array::from_fn(|i| if s[i].abs() > 1e-12 { mul(col(i), 1.0 / s[i]) } else { std::array::from_fn(|k| f32::from(u8::from(k == i))) });
    let (a, b, d) = (c[0][0], c[1][1], c[2][2]);
    let all = a + b + d;
    let q = if all > 0.0 {
        let k = (all + 1.0).sqrt() * 2.0;
        [(c[1][2] - c[2][1]) / k, (c[2][0] - c[0][2]) / k, (c[0][1] - c[1][0]) / k, k / 4.0]
    } else if a > b && a > d {
        let k = (1.0 + a - b - d).max(1e-12).sqrt() * 2.0;
        [k / 4.0, (c[1][0] + c[0][1]) / k, (c[2][0] + c[0][2]) / k, (c[1][2] - c[2][1]) / k]
    } else if b > d {
        let k = (1.0 + b - a - d).max(1e-12).sqrt() * 2.0;
        [(c[1][0] + c[0][1]) / k, k / 4.0, (c[2][1] + c[1][2]) / k, (c[2][0] - c[0][2]) / k]
    } else {
        let k = (1.0 + d - a - b).max(1e-12).sqrt() * 2.0;
        [(c[2][0] + c[0][2]) / k, (c[2][1] + c[1][2]) / k, k / 4.0, (c[0][1] - c[1][0]) / k]
    };
    ([m[3][0], m[3][1], m[3][2]], q, s)
}

/// What undoes a matrix of moves, turns and sizes (one that flattens has nothing that does: as it is).
pub fn undone(m: &M4) -> M4 {
    let a: [[f64; 3]; 3] = std::array::from_fn(|c| std::array::from_fn(|r| f64::from(m[c][r])));
    let part = |i: usize, j: usize| {
        let (p, q, x, y) = ((i + 1) % 3, (i + 2) % 3, (j + 1) % 3, (j + 2) % 3);
        a[p][x] * a[q][y] - a[p][y] * a[q][x]
    };
    let d: f64 = (0..3).map(|j| a[0][j] * part(0, j)).sum();
    if d.abs() < 1e-30 {
        return *m;
    }
    let back: [[f64; 3]; 3] = std::array::from_fn(|c| std::array::from_fn(|r| part(r, c) / d));
    let t: [f64; 3] = std::array::from_fn(|r| -(0..3).map(|c| back[c][r] * f64::from(m[3][c])).sum::<f64>());
    let mut out = ONE;
    (0..3).for_each(|c| (0..3).for_each(|r| out[c][r] = back[c][r] as f32));
    out[3] = [t[0] as f32, t[1] as f32, t[2] as f32, 1.0];
    out
}

fn nothing(m: &M4) -> bool {
    m.iter().flatten().zip(ONE.iter().flatten()).all(|(a, b)| (a - b).abs() < 1e-5)
}

/// A part where its bones have it: `bones`, a matrix for each of its skin's.
pub(super) fn pulled(part: &mut Part, from: &[u32], pulls: &[(u32, f32)], bones: &[M4], alone: &M4) {
    for k in 0..part.pos.len() {
        let mut m = [[0.0f32; 4]; 4];
        let mut sum = 0.0;
        for (j, w) in pulls.get(from[k] as usize..from[k + 1] as usize).unwrap_or_default() {
            if let Some(b) = bones.get(*j as usize).filter(|_| *w > 0.0) {
                sum += w;
                m.iter_mut().flatten().zip(b.iter().flatten()).for_each(|(a, b)| *a += b * w);
            }
        }
        if sum <= 0.0 {
            m = *alone;
            sum = 1.0;
        }
        m.iter_mut().flatten().for_each(|a| *a /= sum);
        part.pos[k] = point(&m, part.pos[k]);
        if let Some(n) = part.normals.get_mut(k) {
            *n = unit(way(&for_normals(&m), *n));
        }
    }
}

impl Track {
    pub fn end(&self) -> f32 {
        self.times.last().copied().unwrap_or(0.0)
    }

    /// Its value at a moment: before the first key and after the last, theirs.
    pub fn at(&self, t: f32) -> [f32; 4] {
        let cubic = self.way == Way::Cubic;
        let value = |i: usize| if cubic { self.values[i * 3 + 1] } else { self.values[i] };
        let next = self.times.partition_point(|x| *x <= t);
        if next == 0 || next == self.times.len() {
            return value(next.saturating_sub(1).min(self.times.len() - 1));
        }
        let long = (self.times[next] - self.times[next - 1]).max(1e-9);
        let k = ((t - self.times[next - 1]) / long).clamp(0.0, 1.0);
        let (a, mut b) = (value(next - 1), value(next));
        let v = match self.way {
            Way::Step => a,
            Way::Cubic => {
                let (out, into) = (self.values[(next - 1) * 3 + 2], self.values[next * 3]);
                let (k2, k3) = (k * k, k * k * k);
                std::array::from_fn(|i| (2.0 * k3 - 3.0 * k2 + 1.0) * a[i] + long * (k3 - 2.0 * k2 + k) * out[i] + (3.0 * k2 - 2.0 * k3) * b[i] + long * (k3 - k2) * into[i])
            }
            Way::Linear => {
                let mut near = a.iter().zip(&b).map(|(a, b)| a * b).sum::<f32>();
                if self.what != What::Turn {
                    return std::array::from_fn(|i| a[i] + (b[i] - a[i]) * k);
                }
                if near < 0.0 {
                    (b, near) = (b.map(|v| -v), -near);
                }
                // (the shorter way round, as fast all along; two that are all but one: straight)
                let far = near.clamp(-1.0, 1.0).acos();
                let (x, y) = if far < 1e-3 { (1.0 - k, k) } else { (((1.0 - k) * far).sin() / far.sin(), (k * far).sin() / far.sin()) };
                std::array::from_fn(|i| a[i] * x + b[i] * y)
            }
        };
        v
    }

    /// How a bone stands at a moment, where the rest of it is `now`.
    pub fn on(&self, mut now: Stand, t: f32) -> Stand {
        let v = self.at(t);
        match self.what {
            What::Move => now.0 = [v[0], v[1], v[2]],
            What::Turn => now.1 = v,
            What::Size => now.2 = [v[0], v[1], v[2]],
        }
        now
    }

    pub fn sound(&self, bones: usize) -> bool {
        self.bone < bones && !self.times.is_empty() && self.values.len() == self.times.len() * if self.way == Way::Cubic { 3 } else { 1 } && self.times.iter().chain(self.values.iter().flatten()).all(|v| v.is_finite()) && self.times.windows(2).all(|w| w[0] <= w[1])
    }
}

impl Clip {
    /// How long it is, in seconds.
    pub fn long(&self) -> f32 {
        self.tracks.iter().map(Track::end).fold(0.0, f32::max)
    }
}

impl Bones {
    /// Where every bone is: as it stands, or as a movement has it at a moment.
    pub fn places(&self, at: Option<(&Clip, f32)>) -> Vec<M4> {
        let mut own: Vec<Stand> = self.bones.iter().map(|b| b.rest).collect();
        if let Some((clip, t)) = at {
            clip.tracks.iter().for_each(|k| own[k.bone] = k.on(own[k.bone], t));
        }
        let own: Vec<M4> = own.iter().map(matrix).collect();
        // (one hangs from one before it: `checked`)
        let mut out: Vec<M4> = Vec::with_capacity(own.len());
        for (b, m) in self.bones.iter().zip(&own) {
            let m = b.up.map_or(*m, |u| times(&out[u], m));
            out.push(m);
        }
        out
    }

    /// The mesh as it is at a moment of a movement (none: as the skeleton stands by itself).
    pub fn posed(&self, s: &Scene, at: Option<(&Clip, f32)>) -> Scene {
        let places = self.places(at);
        let skins: Vec<Vec<M4>> = self.skins.iter().map(|s| s.iter().map(|(b, back)| times(&places[*b], back)).collect()).collect();
        let mut out = s.clone();
        for (part, h) in out.parts.iter_mut().zip(&self.hangs) {
            if let Some(h) = h {
                pulled(part, &h.from, &h.pulls, &skins[h.skin], &ONE);
            }
        }
        out
    }

    /// Whether it is of this mesh: as many parts, and each with as many vertices as hang.
    pub fn fits(&self, s: &Scene) -> bool {
        self.hangs.len() == s.parts.len() && self.hangs.iter().zip(&s.parts).all(|(h, p)| h.as_ref().is_none_or(|h| h.from.len() == p.pos.len() + 1))
    }

    /// Moved, turned and sized together with its mesh.
    pub fn placed(&mut self, m: &M4) {
        if self.bones.is_empty() {
            return;
        }
        // (above all of them: no key and no bone is another then)
        let back = undone(m);
        for b in &mut self.bones {
            b.up = Some(b.up.map_or(0, |u| u + 1));
        }
        self.bones.insert(0, Bone { name: "placed".into(), up: None, rest: stand(m) });
        self.skins.iter_mut().flatten().for_each(|(b, into)| (*b, *into) = (*b + 1, times(into, &back)));
        self.clips.iter_mut().flat_map(|c| &mut c.tracks).for_each(|t| t.bone += 1);
    }

    /// Nothing in it points past what there is; a bone hangs from one before it.
    pub fn checked(mut self, parts: &[Part]) -> Result<Bones, String> {
        let bad = || "骨骼动画的数据坏了".to_owned();
        let n = self.bones.len();
        if self.bones.iter().enumerate().any(|(i, b)| b.up.is_some_and(|u| u >= i) || !b.rest.0.iter().chain(&b.rest.1).chain(&b.rest.2).all(|v| v.is_finite())) {
            return Err(bad());
        }
        if self.skins.iter().flatten().any(|(b, m)| *b >= n || !m.iter().flatten().all(|v| v.is_finite())) || self.hangs.len() != parts.len() {
            return Err(bad());
        }
        for (h, p) in self.hangs.iter().zip(parts) {
            let Some(h) = h else { continue };
            let Some(skin) = self.skins.get(h.skin) else { return Err(bad()) };
            let whole = h.from.len() == p.pos.len() + 1 && h.from.first() == Some(&0) && h.from.last().is_some_and(|e| *e as usize == h.pulls.len()) && h.from.windows(2).all(|w| w[0] <= w[1]);
            if !whole || h.pulls.iter().any(|(j, w)| *j as usize >= skin.len() || !w.is_finite() || *w < 0.0) {
                return Err(bad());
            }
        }
        self.clips.iter_mut().for_each(|c| c.tracks.retain(|t| t.sound(n)));
        self.clips.retain(|c| !c.tracks.is_empty());
        Ok(self)
    }
}

/// A file's model taken apart: its mesh as it was bound, and what moves it (none: nothing does). `clips`: its movements as they were keyed, by
/// the file's nodes; of a kind of file that is read moment by moment, none: they are made of those then.
pub fn of(rig: &Rig, rests: &[Stand], clips: Option<Vec<Clip>>) -> (Scene, Option<Bones>) {
    let mut scene = rig.scene(None);
    let clips = clips.unwrap_or_else(|| moments(rig).into_iter().collect());
    let n = rig.nodes.len();
    let mut keyed = vec![false; n];
    clips.iter().flat_map(|c| &c.tracks).for_each(|t| keyed[t.bone] = true);
    let mut joint = vec![false; n];
    rig.skins.iter().flat_map(|s| &s.joints).filter(|j| j.0 < n).for_each(|j| joint[j.0] = true);
    let up = |mut i: usize, ok: &dyn Fn(usize) -> bool| {
        for _ in 0..=n {
            if ok(i) {
                return Some(i);
            }
            i = rig.nodes[i].up?;
        }
        None
    };
    // (what a part with no skin hangs from, if that moves)
    let holds: Vec<Option<usize>> = rig.held.iter().map(|h| if h.skin.is_some() { None } else { up(h.node, &|i| keyed[i] || joint[i]) }).collect();
    let mut kept = joint;
    holds.iter().flatten().for_each(|i| kept[*i] = true);
    for i in 0..n {
        let mut now = rig.nodes[i].up.filter(|_| kept[i]);
        while let Some(u) = now.filter(|u| !kept[*u]) {
            kept[u] = true;
            now = rig.nodes[u].up;
        }
    }
    if !kept.contains(&true) {
        return (scene, None);
    }
    // (each behind what it hangs from)
    let mut place: Vec<Option<usize>> = vec![None; n];
    let mut bones: Vec<Bone> = Vec::new();
    for i in (0..n).filter(|i| kept[*i]) {
        let mut way = vec![i];
        while let Some(u) = rig.nodes[*way.last().unwrap()].up.filter(|u| place[*u].is_none() && way.len() <= n) {
            way.push(u);
        }
        for k in way.into_iter().rev().filter(|k| place[*k].is_none()).collect::<Vec<_>>() {
            place[k] = Some(bones.len());
            bones.push(Bone { name: rig.nodes[k].name.clone(), up: rig.nodes[k].up.and_then(|u| place[u]), rest: rests[k] });
        }
    }
    let mut out = Bones { bones, ..Bones::default() };
    let stands = out.places(None);
    // (a skinned part as it was bound, put where its first bone stands: as the file shows it, unless that was saved in another pose)
    let mut to: Vec<M4> = Vec::new();
    for s in &rig.skins {
        let there: Vec<(usize, M4)> = s.joints.iter().map(|(j, back)| (place.get(*j).copied().flatten().unwrap_or(0), *back)).collect();
        let c = there.first().map_or(ONE, |(b, back)| times(&stands[*b], back));
        let c = if nothing(&c) { ONE } else { c };
        let back = undone(&c);
        out.skins.push(there.into_iter().map(|(b, into)| (b, if c == ONE { into } else { times(&into, &back) })).collect());
        to.push(c);
    }
    for (k, h) in rig.held.iter().enumerate() {
        let whole = h.from.len() == h.part.pos.len() + 1;
        out.hangs.push(match (h.skin.filter(|_| whole), holds[k].and_then(|i| place[i])) {
            (Some(skin), _) if skin < to.len() => {
                let mut part = h.part.clone();
                if to[skin] != ONE {
                    super::ops::place(&mut part, &to[skin]);
                }
                scene.parts[k] = part;
                Some(Hang { skin, from: h.from.clone(), pulls: h.pulls.clone() })
            }
            (_, Some(b)) => {
                let count = scene.parts[k].pos.len() as u32;
                out.skins.push(vec![(b, undone(&stands[b]))]);
                Some(Hang { skin: out.skins.len() - 1, from: (0..=count).collect(), pulls: vec![(0, 1.0); count as usize] })
            }
            _ => None,
        });
    }
    out.clips = clips
        .into_iter()
        .map(|c| Clip { tracks: c.tracks.into_iter().filter_map(|t| Some(Track { bone: place[t.bone]?, ..t })).collect(), ..c })
        .filter(|c: &Clip| !c.tracks.is_empty())
        .collect();
    (scene, Some(out))
}

/// A movement that is known moment by moment, as keys: only what is another from one to the next.
fn moments(rig: &Rig) -> Option<Clip> {
    let mut tracks = Vec::new();
    for (bone, n) in rig.nodes.iter().enumerate().filter(|(_, n)| n.frames.len() > 1) {
        let mut all: Vec<Stand> = n.frames.iter().map(stand).collect();
        for k in 1..all.len() {
            if all[k].1.iter().zip(all[k - 1].1).map(|(a, b)| a * b).sum::<f32>() < 0.0 {
                all[k].1 = all[k].1.map(|v| -v);
            }
        }
        let times: Vec<f32> = (0..all.len()).map(|k| (k as f64 / rig::RATE) as f32).collect();
        let three = |v: V3| [v[0], v[1], v[2], 0.0];
        for (what, values) in [(What::Move, all.iter().map(|s| three(s.0)).collect::<Vec<_>>()), (What::Turn, all.iter().map(|s| s.1).collect()), (What::Size, all.iter().map(|s| three(s.2)).collect())] {
            let still = |a: &[f32; 4], b: &[f32; 4]| a.iter().zip(b).all(|(a, b)| (a - b).abs() <= 1e-6 * a.abs().max(1.0));
            if values.iter().all(|v| still(v, &values[0])) {
                let rest = stand(&n.rest);
                let as_it_stands = [three(rest.0), rest.1, three(rest.2)][what as usize];
                if !still(&values[0], &as_it_stands) && !still(&values[0].map(|v| -v), &as_it_stands) {
                    tracks.push(Track { bone, what, way: Way::Step, times: vec![0.0], values: vec![values[0]] });
                }
                continue;
            }
            tracks.push(Track { bone, what, way: Way::Linear, times: times.clone(), values });
        }
    }
    (!tracks.is_empty()).then(|| Clip { name: String::new(), tracks })
}
