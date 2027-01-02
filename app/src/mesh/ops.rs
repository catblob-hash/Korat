//! Work on meshes. A vertex of a file is a corner with its own UV and normal; what meets at one place in space (across
//! parts too) is told by [`places`], and what is about the shape itself goes by those.

use std::collections::HashMap;
use std::collections::hash_map::Entry;

use super::math::*;
use super::{Material, Part, Scene, Tex, raster};

fn key(v: V3) -> [u32; 3] {
    // (−0 is 0)
    v.map(|x| (x + 0.0).to_bits())
}

/// A number for each point, the same for points at one place (`near`: within this of each other, 0: exactly), and how
/// many there are.
pub fn places(pos: &[V3], near: f32) -> (Vec<u32>, usize) {
    let mut out = Vec::with_capacity(pos.len());
    let mut n = 0u32;
    if near <= 0.0 {
        let mut seen: HashMap<[u32; 3], u32, Quick> = HashMap::with_capacity_and_hasher(pos.len(), Quick);
        for p in pos {
            out.push(*seen.entry(key(*p)).or_insert_with(|| {
                n += 1;
                n - 1
            }));
        }
        return (out, n as usize);
    }
    // (cells twice as wide as `near`: what is near a point is in the 8 at most round it)
    let mut cells: HashMap<[i64; 3], Vec<(V3, u32)>, Quick> = HashMap::with_hasher(Quick);
    // (in f64: a point near the end of f32 less `near` is no number there, and the cells up to it have no end)
    let near2 = f64::from(near);
    let cell = |v: f64| (v / (2.0 * near2)).floor() as i64;
    for p in pos {
        let (lo, hi) = (p.map(|v| cell(f64::from(v) - near2)), p.map(|v| cell(f64::from(v) + near2)));
        let mut found = None;
        'all: for x in lo[0]..=hi[0] {
            for y in lo[1]..=hi[1] {
                for z in lo[2]..=hi[2] {
                    if let Some((_, i)) = cells.get(&[x, y, z]).and_then(|c| c.iter().find(|(q, _)| len(sub(*q, *p)) <= near)) {
                        found = Some(*i);
                        break 'all;
                    }
                }
            }
        }
        out.push(found.unwrap_or_else(|| {
            cells.entry(p.map(|v| cell(f64::from(v)))).or_default().push((*p, n));
            n += 1;
            n - 1
        }));
    }
    (out, n as usize)
}

/// A quick hash for whole numbers.
#[derive(Clone, Copy, Default)]
pub struct Quick;
pub struct QuickHash(u64);
impl std::hash::BuildHasher for Quick {
    type Hasher = QuickHash;
    fn build_hasher(&self) -> QuickHash {
        QuickHash(0x9E37_79B9_7F4A_7C15)
    }
}
impl std::hash::Hasher for QuickHash {
    fn finish(&self) -> u64 {
        self.0 ^ self.0 >> 32
    }
    fn write(&mut self, b: &[u8]) {
        for c in b.chunks(8) {
            let mut x = [0u8; 8];
            x[..c.len()].copy_from_slice(c);
            self.write_u64(u64::from_le_bytes(x));
        }
    }
    fn write_u32(&mut self, v: u32) {
        self.write_u64(u64::from(v));
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(23) ^ v).wrapping_mul(0xD6E8_FEB8_6659_FD93);
    }
}

/// Every vertex of a scene and every face, as places (`from`: where each part's vertices start).
pub struct Joined {
    pub place: Vec<u32>,
    pub count: usize,
    pub from: Vec<usize>,
    /// (its corners' places, its part, its number there)
    pub tris: Vec<([u32; 3], u32, u32)>,
}

pub fn joined(s: &Scene, near: f32) -> Joined {
    let pos: Vec<V3> = s.parts.iter().flat_map(|p| p.pos.iter().copied()).collect();
    let (place, count) = places(&pos, near);
    let mut from = Vec::new();
    let mut tris = Vec::with_capacity(s.faces());
    let mut at = 0;
    for (k, p) in s.parts.iter().enumerate() {
        from.push(at);
        tris.extend(p.tris.iter().enumerate().map(|(i, t)| (t.map(|v| place[at + v as usize]), k as u32, i as u32)));
        at += p.pos.len();
    }
    Joined { place, count, from, tris }
}

impl Joined {
    fn flat(t: [u32; 3]) -> bool {
        t[0] == t[1] || t[1] == t[2] || t[0] == t[2]
    }
    /// The edges with no face on their other side, as the face there goes along them.
    fn open(&self) -> Vec<(u32, u32, usize)> {
        let mut seen: HashMap<(u32, u32), i32, Quick> = HashMap::with_hasher(Quick);
        let edges = |t: [u32; 3]| [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])];
        for (t, ..) in self.tris.iter().filter(|t| !Self::flat(t.0)) {
            for (a, b) in edges(*t) {
                *seen.entry((a, b)).or_default() += 1;
            }
        }
        let mut out = Vec::new();
        for (i, (t, ..)) in self.tris.iter().enumerate().filter(|(_, t)| !Self::flat(t.0)) {
            out.extend(edges(*t).into_iter().filter(|(a, b)| seen.get(&(*a, *b)) != seen.get(&(*b, *a))).map(|(a, b)| (a, b, i)));
        }
        out
    }
    /// The piece each face is of (faces that share a corner are of one), and how many there are.
    pub fn pieces(&self) -> (Vec<u32>, usize) {
        let mut up: Vec<u32> = (0..self.count as u32).collect();
        fn top(up: &mut [u32], mut i: u32) -> u32 {
            while up[i as usize] != i {
                up[i as usize] = up[up[i as usize] as usize];
                i = up[i as usize];
            }
            i
        }
        for (t, ..) in &self.tris {
            let a = top(&mut up, t[0]);
            for v in &t[1..] {
                let b = top(&mut up, *v);
                up[b as usize] = a;
            }
        }
        let mut names: HashMap<u32, u32, Quick> = HashMap::with_hasher(Quick);
        let of = self
            .tris
            .iter()
            .map(|(t, ..)| {
                let n = names.len() as u32;
                *names.entry(top(&mut up, t[0])).or_insert(n)
            })
            .collect();
        (of, names.len())
    }
}

// ---------------------------------------------------------------- vertices

/// Keeps the vertices some face uses.
pub fn compact(p: &mut Part) {
    let mut to = vec![u32::MAX; p.pos.len()];
    let mut keep: Vec<u32> = Vec::new();
    for i in p.tris.iter_mut().flatten() {
        let t = &mut to[*i as usize];
        if *t == u32::MAX {
            *t = keep.len() as u32;
            keep.push(*i);
        }
        *i = *t;
    }
    take(p, &keep);
}

/// Its vertices made these of them.
fn take(p: &mut Part, ids: &[u32]) {
    fn of<T: Copy>(v: &mut Vec<T>, ids: &[u32]) {
        if !v.is_empty() {
            *v = ids.iter().map(|i| v[*i as usize]).collect();
        }
    }
    of(&mut p.pos, ids);
    of(&mut p.normals, ids);
    of(&mut p.uv, ids);
    of(&mut p.colors, ids);
}

/// Vertices that are the same in all they have made one (`near`: at places this near each other).
pub fn weld(p: &mut Part, near: f32) {
    let (place, _) = places(&p.pos, near);
    type Key = (u32, [u32; 2], [u32; 4], [u32; 3]);
    let mut seen: HashMap<Key, u32, Quick> = HashMap::with_capacity_and_hasher(p.pos.len(), Quick);
    let mut keep = Vec::new();
    let to: Vec<u32> = (0..p.pos.len())
        .map(|i| {
            let k = (place[i], p.uv.get(i).map_or([0; 2], |v| v.map(f32::to_bits)), p.colors.get(i).map_or([0; 4], |v| v.map(f32::to_bits)), p.normals.get(i).map_or([0; 3], |v| key(*v)));
            match seen.entry(k) {
                Entry::Occupied(e) => *e.get(),
                Entry::Vacant(e) => {
                    keep.push(i as u32);
                    *e.insert(keep.len() as u32 - 1)
                }
            }
        })
        .collect();
    p.tris.iter_mut().flatten().for_each(|i| *i = to[*i as usize]);
    p.tris.retain(|t| !Joined::flat(*t));
    take(p, &keep);
}

fn face_normal(p: &Part, t: [u32; 3]) -> V3 {
    let [a, b, c] = t.map(|i| p.pos[i as usize]);
    cross(sub(b, a), sub(c, a))
}

/// Normals from the faces: smooth, but sharp where two faces meet at more than `angle` degrees (180: smooth all over).
pub fn creased(p: &mut Part, angle: f32) {
    let (place, count) = places(&p.pos, 0.0);
    // (a face of nothing has none, and takes what is round it)
    let flat: Vec<V3> = p.tris.iter().map(|t| face_normal(p, *t)).map(|n| if len(n) > 0.0 { mul(n, 1.0 / len(n)) } else { n }).collect();
    let turn = |t: &[u32; 3], c: usize| -> f32 {
        let at = |k: usize| p.pos[t[(c + k) % 3] as usize];
        dot(unit(sub(at(1), at(0))), unit(sub(at(2), at(0)))).clamp(-1.0, 1.0).acos()
    };
    // (the corners at each place)
    let mut start = vec![0u32; count + 1];
    p.tris.iter().flatten().for_each(|i| start[place[*i as usize] as usize + 1] += 1);
    (0..count).for_each(|i| start[i + 1] += start[i]);
    let mut fill = start.clone();
    let mut round = vec![(0u32, 0f32); p.tris.len() * 3];
    for (f, t) in p.tris.iter().enumerate() {
        for c in 0..3 {
            let s = &mut fill[place[t[c] as usize] as usize];
            round[*s as usize] = (f as u32, turn(t, c));
            *s += 1;
        }
    }
    let least = angle.to_radians().cos() - 1e-6;
    let mut made: Vec<V3> = vec![[0.0; 3]; p.pos.len()];
    let mut first: Vec<bool> = vec![false; p.pos.len()];
    let mut others: HashMap<u32, Vec<u32>, Quick> = HashMap::with_hasher(Quick);
    let mut ids: Vec<u32> = (0..p.pos.len() as u32).collect();
    for (f, t) in p.tris.iter_mut().enumerate() {
        for i in t.iter_mut() {
            let at = place[*i as usize] as usize;
            let mut n = [0.0; 3];
            for (g, w) in &round[start[at] as usize..start[at + 1] as usize] {
                if angle >= 180.0 || flat[f] == [0.0; 3] || dot(flat[f], flat[*g as usize]) >= least {
                    n = add(n, mul(flat[*g as usize], *w));
                }
            }
            let n = if dot(n, n) > 1e-12 { unit(n) } else { unit(flat[f]) };
            let v = *i as usize;
            if !first[v] {
                (first[v], made[v]) = (true, n);
            } else if dot(made[v], n) < 0.9999 {
                let o = others.entry(*i).or_default();
                *i = match o.iter().find(|k| dot(made[**k as usize], n) >= 0.9999) {
                    Some(k) => *k,
                    None => {
                        made.push(n);
                        ids.push(*i);
                        o.push(made.len() as u32 - 1);
                        made.len() as u32 - 1
                    }
                };
            }
        }
    }
    p.normals.clear();
    take(p, &ids);
    p.normals = made;
}

/// Normals worked out again after the shape changed: smooth and sharp where they were (a part without: none).
pub fn renormal(s: &mut Scene) {
    let j = joined(s, 0.0);
    for (k, p) in s.parts.iter_mut().enumerate().filter(|(_, p)| !p.normals.is_empty()) {
        let place = &j.place[j.from[k]..];
        let mut sums: HashMap<(u32, [i16; 3]), V3, Quick> = HashMap::with_hasher(Quick);
        let old: Vec<(u32, [i16; 3])> = p.normals.iter().enumerate().map(|(i, n)| (place[i], n.map(|v| (v * 100.0).round() as i16))).collect();
        for t in &p.tris {
            let n = face_normal(p, *t);
            // (a vertex counts once a place and direction)
            let mut ks = t.map(|i| old[i as usize]);
            ks.sort_unstable();
            for (c, k) in ks.iter().enumerate().filter(|(c, k)| *c == 0 || ks[c - 1] != **k) {
                let _ = c;
                let s = sums.entry(*k).or_default();
                *s = add(*s, n);
            }
        }
        for (n, k) in p.normals.iter_mut().zip(&old) {
            if let Some(s) = sums.get(k).filter(|s| dot(**s, **s) > 0.0) {
                *n = unit(*s);
            }
        }
    }
}

pub fn flip(p: &mut Part) {
    p.tris.iter_mut().for_each(|t| t.swap(1, 2));
    p.normals.iter_mut().for_each(|n| *n = mul(*n, -1.0));
}

/// Puts a part where a matrix has it (its faces stay outside out where it mirrors).
pub fn place(p: &mut Part, m: &M4) {
    if *m == ONE {
        return;
    }
    p.pos.iter_mut().for_each(|v| *v = point(m, *v));
    let n = for_normals(m);
    p.normals.iter_mut().for_each(|v| *v = unit(way(&n, *v)));
    if det(m) < 0.0 {
        p.tris.iter_mut().for_each(|t| t.swap(1, 2));
    }
}

pub fn transform(s: &mut Scene, m: &M4) {
    s.parts.iter_mut().for_each(|p| place(p, m));
}

/// Made this large (`side`: 0–2 its width, height or depth, else its longest) and put on the floor in the middle, or
/// with its middle at 0.
pub fn normalize(s: &mut Scene, size: f32, side: usize, floor: bool) {
    let b = s.bounds();
    let d = b.size();
    let now = if side < 3 { d[side] } else { d[0].max(d[1]).max(d[2]) };
    let k = if now > 1e-20 && size > 0.0 { size / now } else { 1.0 };
    let mut at = b.middle();
    if floor {
        at[1] = b.lo[1];
    }
    transform(s, &times(&scaled([k; 3]), &moved(mul(at, -1.0))));
}

// ---------------------------------------------------------------- what is there

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Info {
    pub faces: usize,
    /// (places in space)
    pub vertices: usize,
    pub parts: usize,
    pub pieces: usize,
    pub materials: usize,
    pub pictures: usize,
    pub size: V3,
    pub area: f64,
    pub volume: f64,
    /// Edges with nothing on their other side (0: closed all round).
    pub open: usize,
    pub bones: usize,
    pub moves: usize,
}

pub fn info(s: &Scene) -> Info {
    let j = joined(s, 0.0);
    let (mut area, mut volume) = (0.0, 0.0);
    for p in &s.parts {
        for t in &p.tris {
            let [a, b, c] = t.map(|i| p.pos[i as usize]);
            area += f64::from(len(cross(sub(b, a), sub(c, a)))) / 2.0;
            volume += f64::from(dot(a, cross(b, c))) / 6.0;
        }
    }
    let mut used: Vec<bool> = vec![false; j.count];
    j.tris.iter().flat_map(|t| t.0).for_each(|v| used[v as usize] = true);
    let mut pictures: Vec<usize> = s.materials.iter().flat_map(|m| m.texs()).flatten().collect();
    pictures.sort_unstable();
    pictures.dedup();
    Info {
        faces: s.faces(),
        vertices: used.iter().filter(|u| **u).count(),
        parts: s.parts.len(),
        pieces: j.pieces().1,
        materials: s.materials.len(),
        pictures: pictures.len(),
        size: s.bounds().size(),
        area,
        volume,
        open: j.open().len(),
        bones: s.bones,
        moves: s.moves,
    }
}

/// A part's colour at each vertex (linear): its own, its material's, its picture's there.
pub fn vertex_colors(s: &Scene, p: &Part) -> Vec<[f32; 4]> {
    let m = p.material.and_then(|m| s.materials.get(m));
    let base = m.map_or([1.0; 4], |m| m.base);
    let tex = m.and_then(|m| m.base_tex).filter(|_| !p.uv.is_empty()).and_then(|t| s.images[t].image().ok());
    (0..p.pos.len())
        .map(|i| {
            let own = p.colors.get(i).copied().unwrap_or([1.0; 4]);
            // (at a picture's very edge its other edge does not count)
            let within = |v: f32, n: u32| if (0.0..=1.0).contains(&v) { v.clamp(0.5 / n as f32, 1.0 - 0.5 / n as f32) } else { v };
            let t = tex.map_or([1.0; 4], |t| raster::sample(t, [within(p.uv[i][0], t.width()), within(p.uv[i][1], t.height())], true));
            std::array::from_fn(|c| own[c] * base[c] * t[c])
        })
        .collect()
}

/// A material's colour as a whole (linear).
pub fn overall(s: &Scene, m: &Material) -> [f32; 4] {
    let t = m.base_tex.and_then(|t| s.images[t].sizes().ok()).and_then(|v| v.last()).map_or([1.0; 4], |t| raster::sample(t, [0.5, 0.5], true));
    std::array::from_fn(|c| m.base[c] * t[c])
}

// ---------------------------------------------------------------- several

/// Scenes in one.
pub fn merge(all: &[Scene]) -> Scene {
    let mut out = Scene::default();
    for s in all {
        let (m, i) = (out.materials.len(), out.images.len());
        out.images.extend(s.images.iter().cloned());
        out.materials.extend(s.materials.iter().map(|x| {
            let mut x = x.clone();
            x.texs_mut().into_iter().for_each(|t| *t = t.map(|t| t + i));
            x
        }));
        out.parts.extend(s.parts.iter().map(|p| Part { material: p.material.map(|x| x + m), ..p.clone() }));
        out.bones += s.bones;
        out.moves += s.moves;
    }
    out
}

/// A scene of only some of another's faces (by part: which faces of it), with the materials and pictures those use.
fn only(s: &Scene, keep: &[Vec<u32>]) -> Scene {
    let mut out = Scene::default();
    let (mut mats, mut imgs): (HashMap<usize, usize>, HashMap<usize, usize>) = Default::default();
    for (p, k) in s.parts.iter().zip(keep).filter(|(_, k)| !k.is_empty()) {
        let material = p.material.map(|m| {
            *mats.entry(m).or_insert_with(|| {
                let mut x = s.materials[m].clone();
                x.texs_mut().into_iter().for_each(|t| {
                    *t = t.map(|t| {
                        *imgs.entry(t).or_insert_with(|| {
                            out.images.push(s.images[t].clone());
                            out.images.len() - 1
                        })
                    })
                });
                out.materials.push(x);
                out.materials.len() - 1
            })
        });
        let mut q = Part { material, tris: k.iter().map(|i| p.tris[*i as usize]).collect(), ..p.clone() };
        compact(&mut q);
        out.parts.push(q);
    }
    out
}

/// A scene a part.
pub fn by_part(s: &Scene) -> Vec<Scene> {
    (0..s.parts.len()).map(|k| only(s, &s.parts.iter().enumerate().map(|(i, p)| if i == k { (0..p.tris.len() as u32).collect() } else { Vec::new() }).collect::<Vec<_>>())).collect()
}

/// The surface each piece has.
fn surfaces(s: &Scene, j: &Joined, of: &[u32], n: usize) -> Vec<f32> {
    let mut out = vec![0f32; n];
    for ((_, p, i), k) in j.tris.iter().zip(of) {
        let part = &s.parts[*p as usize];
        let [a, b, c] = part.tris[*i as usize].map(|v| part.pos[v as usize]);
        let n = cross(sub(b, a), sub(c, a));
        out[*k as usize] += dot(n, n).sqrt() / 2.0;
    }
    out
}

/// A scene a piece, the largest first (`least`: those with this share of all its surface or more).
pub fn by_piece(s: &Scene, least: f32) -> Vec<Scene> {
    let j = joined(s, s.bounds().size().iter().fold(0f32, |a, b| a.max(*b)) * 1e-6);
    let (of, n) = j.pieces();
    let size = surfaces(s, &j, &of, n);
    let least = least * size.iter().sum::<f32>();
    let mut order: Vec<usize> = (0..n).filter(|k| size[*k] >= least).collect();
    order.sort_by(|a, b| size[*b].total_cmp(&size[*a]).then(a.cmp(b)));
    let mut spot = vec![usize::MAX; n];
    order.iter().enumerate().for_each(|(i, k)| spot[*k] = i);
    let mut keep: Vec<Vec<Vec<u32>>> = order.iter().map(|_| vec![Vec::new(); s.parts.len()]).collect();
    for ((_, part, i), k) in j.tris.iter().zip(of) {
        if let Some(v) = keep.get_mut(spot[k as usize]) {
            v[*part as usize].push(*i);
        }
    }
    keep.iter().map(|k| only(s, k)).collect()
}

// ---------------------------------------------------------------- shape

/// Taubin's smoothing: evens out bumps without shrinking (`strength` 0–1, `times` over); open edges stay.
pub fn smooth(s: &mut Scene, strength: f32, rounds: usize) {
    let j = joined(s, 0.0);
    let mut pos: Vec<V3> = vec![[0.0; 3]; j.count];
    s.parts.iter().flat_map(|p| &p.pos).zip(&j.place).for_each(|(p, i)| pos[*i as usize] = *p);
    let mut held = vec![false; j.count];
    for (a, b, _) in j.open() {
        (held[a as usize], held[b as usize]) = (true, true);
    }
    let mut edges: Vec<(u32, u32)> = j.tris.iter().filter(|t| !Joined::flat(t.0)).flat_map(|(t, ..)| [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])]).map(|(a, b)| (a.min(b), a.max(b))).collect();
    edges.sort_unstable();
    edges.dedup();
    let mut round = vec![0f32; j.count];
    edges.iter().for_each(|(a, b)| {
        round[*a as usize] += 1.0;
        round[*b as usize] += 1.0;
    });
    let up = strength.clamp(0.0, 1.0) * 0.63;
    // (the step back a little larger than the step in: what is large stays its size)
    let back = -up / (1.0 - 0.1 * up);
    let mut sums = vec![[0f32; 3]; j.count];
    for _ in 0..rounds {
        for step in [up, back] {
            sums.fill([0.0; 3]);
            for (a, b) in &edges {
                let (a, b) = (*a as usize, *b as usize);
                sums[a] = add(sums[a], pos[b]);
                sums[b] = add(sums[b], pos[a]);
            }
            for i in (0..j.count).filter(|i| !held[*i] && round[*i] > 0.0) {
                pos[i] = mix(pos[i], mul(sums[i], 1.0 / round[i]), step);
            }
        }
    }
    s.parts.iter_mut().flat_map(|p| &mut p.pos).zip(&j.place).for_each(|(p, i)| *p = pos[*i as usize]);
    renormal(s);
}

/// What was done to a mesh to mend it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Mended {
    pub dropped: usize,
    pub turned: usize,
    pub filled: usize,
}

/// Mends a mesh: vertices nearly at one place joined, faces of nothing and faces twice there dropped, faces turned to
/// face one way (outside), pieces under `least` of all its surface dropped, holes of up to `hole` edges closed.
pub fn repair(s: &mut Scene, least: f32, hole: usize) -> Mended {
    let mut done = Mended::default();
    let before = s.faces();
    let near = s.bounds().size().iter().fold(0f32, |a, b| a.max(*b)) * 1e-5;
    // (every vertex exactly at its place, so that what is done after need not ask how near)
    let j = joined(s, near);
    let mut pos: Vec<Option<V3>> = vec![None; j.count];
    s.parts.iter_mut().flat_map(|p| &mut p.pos).zip(&j.place).for_each(|(p, i)| *p = *pos[*i as usize].get_or_insert(*p));
    let mut seen: std::collections::HashSet<[u32; 3], Quick> = std::collections::HashSet::with_hasher(Quick);
    let mut keep: Vec<Vec<bool>> = s.parts.iter().map(|p| vec![false; p.tris.len()]).collect();
    for (t, p, i) in &j.tris {
        let mut k = *t;
        k.sort_unstable();
        keep[*p as usize][*i as usize] = !Joined::flat(*t) && seen.insert(k);
    }
    for (p, k) in s.parts.iter_mut().zip(keep) {
        let mut k = k.into_iter();
        p.tris.retain(|_| k.next().unwrap());
    }
    if least > 0.0 {
        let j = joined(s, 0.0);
        let (of, n) = j.pieces();
        let size = surfaces(s, &j, &of, n);
        let (most, least) = (size.iter().copied().fold(0f32, f32::max), least * size.iter().sum::<f32>());
        let mut of = of.into_iter();
        for p in &mut s.parts {
            p.tris.retain(|_| {
                let c = size[of.next().unwrap() as usize];
                // (never the largest)
                c >= most || c >= least
            });
        }
    }
    done.dropped = before - s.faces();
    done.turned = face_one_way(s);
    done.filled = fill(s, hole);
    s.parts.retain(|p| !p.tris.is_empty());
    s.parts.iter_mut().for_each(compact);
    done
}

/// Turns faces so that neighbours go round the same way, and closed pieces face out: how many were turned.
fn face_one_way(s: &mut Scene) -> usize {
    let j = joined(s, 0.0);
    let mut by: HashMap<(u32, u32), [u32; 2], Quick> = HashMap::with_capacity_and_hasher(j.tris.len() * 2, Quick);
    let mut many: std::collections::HashSet<(u32, u32), Quick> = std::collections::HashSet::with_hasher(Quick);
    let edges = |t: [u32; 3]| [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])];
    for (i, (t, ..)) in j.tris.iter().enumerate() {
        for (a, b) in edges(*t) {
            let k = (a.min(b), a.max(b));
            match by.entry(k) {
                Entry::Vacant(e) => drop(e.insert([i as u32, u32::MAX])),
                Entry::Occupied(mut e) if e.get()[1] == u32::MAX => e.get_mut()[1] = i as u32,
                Entry::Occupied(_) => drop(many.insert(k)),
            }
        }
    }
    let at = |p: u32, i: u32, t: [u32; 3], s: &Scene| -> V3 { s.parts[p as usize].pos[s.parts[p as usize].tris[i as usize][t[0] as usize] as usize] };
    let mut turned = vec![false; j.tris.len()];
    let mut seen = vec![false; j.tris.len()];
    let mut count = 0;
    for first in 0..j.tris.len() {
        if seen[first] {
            continue;
        }
        seen[first] = true;
        let mut piece = vec![first];
        let mut k = 0;
        let mut closed = true;
        while k < piece.len() {
            let f = piece[k];
            k += 1;
            for (a, b) in edges(j.tris[f].0) {
                let e = (a.min(b), a.max(b));
                let [x, y] = by[&e];
                let g = if x as usize == f { y } else { x };
                if g == u32::MAX || many.contains(&e) {
                    closed = false;
                    continue;
                }
                let g = g as usize;
                if !seen[g] {
                    seen[g] = true;
                    // (neighbours go along their edge in opposite ways)
                    let same = edges(j.tris[g].0).contains(&(a, b));
                    turned[g] = turned[f] ^ same;
                    piece.push(g);
                }
            }
        }
        let volume: f64 = piece
            .iter()
            .map(|f| {
                let (_, p, i) = j.tris[*f];
                let [a, b, c] = [0, 1, 2].map(|k| at(p, i, [k, 0, 0], s));
                f64::from(dot(a, cross(b, c))) * if turned[*f] { -1.0 } else { 1.0 }
            })
            .sum();
        let wrong = if closed { volume < 0.0 } else { piece.iter().filter(|f| turned[**f]).count() * 2 > piece.len() };
        if wrong {
            piece.iter().for_each(|f| turned[*f] = !turned[*f]);
        }
        count += piece.iter().filter(|f| turned[**f]).count();
    }
    if count > 0 {
        for ((_, p, i), _) in j.tris.iter().zip(&turned).filter(|(_, t)| **t) {
            s.parts[*p as usize].tris[*i as usize].swap(1, 2);
        }
        // (their normals: of the side they face now)
        for p in s.parts.iter_mut().filter(|p| !p.normals.is_empty()) {
            let mut sums = vec![[0f32; 3]; p.pos.len()];
            for t in &p.tris {
                let n = face_normal(p, *t);
                t.iter().for_each(|i| sums[*i as usize] = add(sums[*i as usize], n));
            }
            p.normals.iter_mut().zip(sums).filter(|(n, s)| dot(**n, *s) < 0.0).for_each(|(n, _)| *n = mul(*n, -1.0));
        }
    }
    count
}

/// Closes the holes of up to `most` edges: how many.
fn fill(s: &mut Scene, most: usize) -> usize {
    if most < 3 {
        return 0;
    }
    let j = joined(s, 0.0);
    // (the way round a hole is the other way along its edges; a place where two holes touch is left)
    let mut next: HashMap<u32, Option<(u32, usize)>, Quick> = HashMap::with_hasher(Quick);
    let mut order = Vec::new();
    for (a, b, f) in j.open() {
        next.entry(b).and_modify(|e| *e = None).or_insert(Some((a, f)));
        order.push(b);
    }
    let mut gone: std::collections::HashSet<u32, Quick> = std::collections::HashSet::with_hasher(Quick);
    let mut filled = 0;
    for start in order {
        let (mut ring, mut at) = (Vec::new(), start);
        while let Some(Some((to, f))) = next.get(&at) {
            if gone.contains(&at) || ring.len() > most {
                break;
            }
            gone.insert(at);
            ring.push((at, *f));
            at = *to;
            if at == start {
                break;
            }
        }
        if at != start || ring.len() < 3 || ring.len() > most {
            continue;
        }
        // (its corners as vertices of the first face's part: that face's own there, or copies)
        let part = j.tris[ring[0].1].1;
        let mut face = Vec::new();
        for (v, f) in &ring {
            let (t, p, i) = j.tris[*f];
            let c = t.iter().position(|x| x == v).unwrap_or(0);
            let id = s.parts[p as usize].tris[i as usize][c];
            face.push(if p == part { id } else { copy(s, p as usize, id, part as usize) });
        }
        let p = &mut s.parts[part as usize];
        let at = |i: usize| p.pos[face[i % face.len()] as usize];
        let n = (0..face.len()).fold([0.0; 3], |n, i| add(n, cross(at(i), at(i + 1))));
        let u = unit(sub(at(1), at(0)));
        let v = unit(cross(n, u));
        let flat: Vec<[f32; 2]> = (0..face.len()).map(|i| [dot(at(i), u), dot(at(i), v)]).collect();
        let mut cut = super::shapes::ears(&flat);
        if cut.len() + 2 != face.len() {
            cut = (1..face.len() as u32 - 1).map(|i| [0, i, i + 1]).collect();
        }
        p.tris.extend(cut.into_iter().map(|t| t.map(|i| face[i as usize])));
        filled += 1;
    }
    filled
}

/// A vertex of one part put into another.
fn copy(s: &mut Scene, from: usize, id: u32, to: usize) -> u32 {
    let i = id as usize;
    let f = &s.parts[from];
    let (pos, n, uv, c) = (f.pos[i], f.normals.get(i).copied(), f.uv.get(i).copied(), f.colors.get(i).copied());
    let t = &mut s.parts[to];
    let had = t.pos.len();
    if !t.normals.is_empty() || had == 0 {
        t.normals.push(n.unwrap_or([0.0, 1.0, 0.0]));
    }
    if !t.uv.is_empty() || had == 0 {
        t.uv.push(uv.unwrap_or([0.0; 2]));
    }
    if !t.colors.is_empty() || had == 0 {
        t.colors.push(c.unwrap_or([1.0; 4]));
    }
    t.pos.push(pos);
    had as u32
}

// ---------------------------------------------------------------- pictures on it

/// Lays UVs out anew: from the front (a picture of its front fits it), or (`boxed`) from the side each face looks to.
pub fn project(s: &mut Scene, boxed: bool) {
    let b = s.bounds();
    let d = b.size().map(|v| if v > 0.0 { v } else { 1.0 });
    let most = d[0].max(d[1]).max(d[2]);
    for p in &mut s.parts {
        if !boxed {
            p.uv = p.pos.iter().map(|v| [(v[0] - b.lo[0]) / d[0], 1.0 - (v[1] - b.lo[1]) / d[1]]).collect();
            continue;
        }
        let mut seen: HashMap<(u32, u8), u32, Quick> = HashMap::with_hasher(Quick);
        let (mut ids, mut uv) = (Vec::new(), Vec::new());
        for f in 0..p.tris.len() {
            let n = face_normal(p, p.tris[f]);
            let a = n.map(f32::abs);
            let axis = if a[0] >= a[1] && a[0] >= a[2] {
                0
            } else if a[1] >= a[2] {
                1
            } else {
                2
            };
            let side = axis as u8 * 2 + u8::from(n[axis] < 0.0);
            for c in 0..3 {
                let i = p.tris[f][c];
                p.tris[f][c] = *seen.entry((i, side)).or_insert_with(|| {
                    let v = sub(p.pos[i as usize], b.lo).map(|v| v / most);
                    let at = |i: usize| b.size()[i] / most;
                    ids.push(i);
                    uv.push(match side {
                        0 => [at(2) - v[2], at(1) - v[1]],
                        1 => [v[2], at(1) - v[1]],
                        2 => [v[0], v[2]],
                        3 => [v[0], at(2) - v[2]],
                        4 => [v[0], at(1) - v[1]],
                        _ => [at(0) - v[0], at(1) - v[1]],
                    });
                    ids.len() as u32 - 1
                });
            }
        }
        p.uv.clear();
        take(p, &ids);
        p.uv = uv;
    }
}

/// The pictures [`dress`] puts on.
#[derive(Default)]
pub struct Dress {
    pub color: Option<Tex>,
    pub normal: Option<Tex>,
    pub metal: Option<Tex>,
}

/// Puts pictures on every material (parts without one get one).
pub fn dress(s: &mut Scene, d: Dress) {
    if s.parts.iter().any(|p| p.material.is_none()) {
        s.materials.push(Material::default());
        let i = s.materials.len() - 1;
        s.parts.iter_mut().filter(|p| p.material.is_none()).for_each(|p| p.material = Some(i));
    }
    let [color, normal, metal] = [d.color, d.normal, d.metal].map(|t| t.map(|t| s.put(t)));
    for m in &mut s.materials {
        if color.is_some() {
            (m.base_tex, m.base) = (color, [1.0, 1.0, 1.0, m.base[3]]);
        }
        if normal.is_some() {
            m.normal_tex = normal;
        }
        if metal.is_some() {
            (m.metal_tex, m.metallic, m.roughness) = (metal, 1.0, 1.0);
        }
    }
    if color.is_some() {
        s.parts.iter_mut().for_each(|p| p.colors.clear());
    }
}
