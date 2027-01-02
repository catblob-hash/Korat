//! Fewer faces by quadric edge collapse: the vertex whose going changes the shape least goes into a neighbour, again and
//! again. A vertex of a seam (two UVs or materials at one place) only goes along the seam, one of an open edge only along
//! the edge, so that pictures and holes stay where they are.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use super::{Scene, ops};

type P = [f64; 3];

/// The error of a place against planes: v·A·v + 2b·v + c.
#[derive(Clone, Copy, Default)]
struct Quadric([f64; 10]);

impl Quadric {
    fn plane(n: P, d: f64, w: f64) -> Quadric {
        let [a, b, c] = n;
        Quadric([a * a, a * b, a * c, b * b, b * c, c * c, a * d, b * d, c * d, d * d].map(|v| v * w))
    }
    fn add(&mut self, o: &Quadric) {
        self.0.iter_mut().zip(o.0).for_each(|(a, b)| *a += b);
    }
    fn at(&self, p: P) -> f64 {
        let q = &self.0;
        let [x, y, z] = p;
        (q[0] * x * x + q[3] * y * y + q[5] * z * z + 2.0 * (q[1] * x * y + q[2] * x * z + q[4] * y * z) + 2.0 * (q[6] * x + q[7] * y + q[8] * z) + q[9]).max(0.0)
    }
}

fn less(a: P, b: P) -> P {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn over(a: P, b: P) -> P {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn on(a: P, b: P) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// A vertex that may go: how much that costs, into which.
struct Go {
    cost: f64,
    from: u32,
    to: u32,
    turn: u32,
}
impl PartialEq for Go {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for Go {}
impl PartialOrd for Go {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Go {
    fn cmp(&self, o: &Self) -> Ordering {
        // (the cheapest first; of two alike the lower number, so that it comes out the same every time)
        o.cost.total_cmp(&self.cost).then(o.from.cmp(&self.from))
    }
}

struct Net {
    /// A face's corners, as vertices with their own UV.
    tris: Vec<[u32; 3]>,
    live: Vec<bool>,
    /// The place of each vertex.
    place: Vec<u32>,
    pos: Vec<P>,
    q: Vec<Quadric>,
    /// The faces at each place.
    at: Vec<Vec<u32>>,
    turn: Vec<u32>,
    /// What each vertex has beside its place, for the nearest one across a seam.
    uv: Vec<[f32; 2]>,
    part: Vec<u32>,
    /// Whether seams hold.
    keep: bool,
}

impl Net {
    fn spots(&self, f: u32) -> [u32; 3] {
        self.tris[f as usize].map(|v| self.place[v as usize])
    }

    /// The places round one, and how many of its faces have each.
    fn round(&self, a: u32, out: &mut Vec<(u32, u32)>) {
        out.clear();
        for f in &self.at[a as usize] {
            for p in self.spots(*f).into_iter().filter(|p| *p != a) {
                match out.iter_mut().find(|x| x.0 == p) {
                    Some(x) => x.1 += 1,
                    None => out.push((p, 1)),
                }
            }
        }
    }

    /// Whether `a` may go into `b`, and which of `a`'s vertices then are which of `b`'s.
    fn may(&self, a: u32, b: u32, shared: u32, edge: bool, map: &mut Vec<(u32, u32)>, near: &mut Vec<(u32, u32)>) -> bool {
        // (one of an open edge goes along it; any other has a face on both sides)
        if shared != if edge { 1 } else { 2 } {
            return false;
        }
        map.clear();
        for f in &self.at[a as usize] {
            let (t, s) = (self.tris[*f as usize], self.spots(*f));
            let i = s.iter().position(|p| *p == a).unwrap_or(0);
            let to = s.iter().position(|p| *p == b).map(|k| t[k]);
            match map.iter_mut().find(|m| m.0 == t[i]) {
                Some(m) => {
                    if let Some(to) = to {
                        if m.1 != u32::MAX && m.1 != to {
                            return false;
                        }
                        m.1 = to;
                    }
                }
                None => map.push((t[i], to.unwrap_or(u32::MAX))),
            }
            if to.is_none() {
                // (it must not turn over, nor become nothing)
                let p = s.map(|p| self.pos[p as usize]);
                let mut n = p;
                n[i] = self.pos[b as usize];
                let normal = |p: [P; 3]| over(less(p[1], p[0]), less(p[2], p[0]));
                let (x, y) = (normal(p), normal(n));
                let (xx, yy) = (on(x, x), on(y, y));
                if on(x, y) <= 0.4 * (xx * yy).sqrt() {
                    return false;
                }
                // (nor a needle, unless it was one)
                let long = |p: [P; 3]| [less(p[1], p[0]), less(p[2], p[1]), less(p[0], p[2])].map(|e| on(e, e)).into_iter().fold(0.0, f64::max);
                let (a, b) = (xx / long(p).powi(2), yy / long(n).powi(2));
                if b < 0.0016 && b < a {
                    return false;
                }
            }
        }
        for m in map.iter_mut().filter(|m| m.1 == u32::MAX) {
            if self.keep {
                return false;
            }
            // (across a seam: the vertex there whose place on the picture is nearest)
            let own = |v: u32| (self.part[v as usize], self.uv[v as usize]);
            let (part, uv) = own(m.0);
            let far = |v: u32| own(v).1.iter().zip(uv).map(|(a, b)| (a - b).powi(2)).sum::<f32>();
            let there = self.at[b as usize].iter().flat_map(|f| self.tris[*f as usize]).filter(|v| self.place[*v as usize] == b && self.part[*v as usize] == part);
            let Some(v) = there.min_by(|x, y| far(*x).total_cmp(&far(*y))) else { return false };
            m.1 = v;
        }
        // (they have in common only what their common faces have: else two sheets would become one)
        self.round(b, near);
        let mut common = 0;
        for f in &self.at[a as usize] {
            let s = self.spots(*f);
            let has = s.contains(&b);
            for p in s.into_iter().filter(|p| *p != a && *p != b) {
                if near.iter().any(|n| n.0 == p) {
                    // (each neighbour is in two faces of `a`; in one of them that has `b` it counts once)
                    if has {
                        common += 2;
                    } else {
                        common -= 1;
                    }
                }
            }
        }
        // (a neighbour in a face with `b` and in another: 2 − 1; an open edge's: 2)
        let open = if edge { self.apex_open(a, b) } else { 0 };
        common == shared as i32 + open
    }

    /// For an edge that is open: 1 if the third corner of its only face is itself joined to `a` by an open edge.
    fn apex_open(&self, a: u32, b: u32) -> i32 {
        let Some(c) = self.at[a as usize].iter().map(|f| self.spots(*f)).find(|s| s.contains(&b)).and_then(|s| s.into_iter().find(|p| *p != a && *p != b)) else { return 0 };
        i32::from(self.at[a as usize].iter().filter(|f| self.spots(**f).contains(&c)).count() == 1)
    }

    /// The best a place can do.
    fn best(&self, a: u32, room: &mut Room) -> Option<Go> {
        let Room { near, order, map, other } = room;
        self.round(a, near);
        if near.iter().any(|n| n.1 > 2) {
            return None;
        }
        let edge = near.iter().any(|n| n.1 == 1);
        let from = self.pos[a as usize];
        order.clear();
        order.extend(near.iter().filter(|n| !edge || n.1 == 1).map(|n| {
            let to = self.pos[n.0 as usize];
            let d = less(to, from);
            let l = on(d, d);
            // (where it is flat all cost nothing: the short ones first, which leaves better triangles)
            (self.q[a as usize].at(to) + self.q[n.0 as usize].at(to) + l * l * 1e-6, n.0, n.1)
        }));
        order.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        order.iter().find(|(_, b, n)| self.may(a, *b, *n, edge, map, other)).map(|(cost, to, _)| Go { cost: *cost, from: a, to: *to, turn: self.turn[a as usize] })
    }
}

#[derive(Default)]
struct Room {
    near: Vec<(u32, u32)>,
    order: Vec<(f64, u32, u32)>,
    map: Vec<(u32, u32)>,
    other: Vec<(u32, u32)>,
}

/// Brings a scene down to about this many faces. `keep`: seams of UVs and materials hold, even if it ends with more;
/// without, they give way once nothing else is left.
pub fn simplify(s: &mut Scene, target: usize, keep: bool) {
    if s.faces() <= target {
        return;
    }
    // (corners that differ only in their normal are one: normals are worked out anew after)
    let hard: Vec<Option<bool>> = s
        .parts
        .iter_mut()
        .map(|p| {
            let had = !p.normals.is_empty();
            let mut bare = std::mem::take(p);
            let before = {
                let mut all = bare.clone();
                ops::weld(&mut all, 0.0);
                all.pos.len()
            };
            bare.normals.clear();
            ops::weld(&mut bare, 0.0);
            let split = had && bare.pos.len() < before;
            *p = bare;
            had.then_some(split)
        })
        .collect();
    let j = ops::joined(s, 0.0);
    let mut n = Net {
        tris: Vec::with_capacity(j.tris.len()),
        live: Vec::with_capacity(j.tris.len()),
        pos: vec![[0.0; 3]; j.count],
        q: vec![Quadric::default(); j.count],
        at: vec![Vec::new(); j.count],
        turn: vec![0; j.count],
        uv: Vec::with_capacity(j.place.len()),
        part: Vec::with_capacity(j.place.len()),
        place: j.place,
        keep: true,
    };
    // (to 1 across and about 0, so that nothing depends on its size)
    let b = s.bounds();
    let (mid, big) = (b.middle(), f64::from(b.size().iter().fold(1e-20f32, |a, b| a.max(*b))));
    for (k, p) in s.parts.iter().enumerate() {
        for (i, v) in p.pos.iter().enumerate() {
            let at = n.uv.len();
            n.pos[n.place[at] as usize] = std::array::from_fn(|c| f64::from(v[c] - mid[c]) / big);
            n.uv.push(p.uv.get(i).copied().unwrap_or_default());
            n.part.push(k as u32);
        }
        n.tris.extend(p.tris.iter().map(|t| t.map(|i| i + j.from[k] as u32)));
    }
    for f in 0..n.tris.len() {
        let t = n.spots(f as u32);
        let flat = t[0] == t[1] || t[1] == t[2] || t[0] == t[2];
        n.live.push(!flat);
        if !flat {
            t.iter().for_each(|p| n.at[*p as usize].push(f as u32));
        }
    }
    // (the planes of the faces, and at an edge or a seam one standing on it)
    let mut sides: std::collections::HashMap<(u32, u32), u32, ops::Quick> = std::collections::HashMap::with_hasher(ops::Quick);
    let mut whole: std::collections::HashSet<(u32, u32), ops::Quick> = std::collections::HashSet::with_hasher(ops::Quick);
    let live = |n: &Net| (0..n.tris.len()).filter(|f| n.live[*f]).collect::<Vec<_>>();
    let faces = live(&n);
    for f in &faces {
        let (v, p) = (n.tris[*f], n.spots(*f as u32));
        for i in 0..3 {
            *sides.entry((p[i], p[(i + 1) % 3])).or_default() += 1;
            whole.insert((v[i], v[(i + 1) % 3]));
        }
    }
    for f in &faces {
        let (v, p) = (n.tris[*f], n.spots(*f as u32));
        let at = p.map(|p| n.pos[p as usize]);
        let c = over(less(at[1], at[0]), less(at[2], at[0]));
        let area = on(c, c).sqrt();
        if area <= 0.0 {
            continue;
        }
        let up = c.map(|v| v / area);
        let q = Quadric::plane(up, -on(up, at[0]), area / 2.0);
        p.iter().for_each(|p| n.q[*p as usize].add(&q));
        for i in 0..3 {
            let k = (i + 1) % 3;
            let open = !sides.contains_key(&(p[k], p[i]));
            if open || !whole.contains(&(v[k], v[i])) {
                let e = less(at[k], at[i]);
                let l = on(e, e).sqrt();
                let side = over(e, up).map(|v| v / l.max(1e-30));
                let q = Quadric::plane(side, -on(side, at[i]), l * l * if open { 10.0 } else { 1.0 });
                n.q[p[i] as usize].add(&q);
                n.q[p[k] as usize].add(&q);
            }
        }
    }
    drop((sides, whole));
    let mut left = faces.len();
    let mut room = Room::default();
    let mut again = Vec::new();
    for hold in [true, false] {
        n.keep = hold;
        if left <= target || (!hold && keep) {
            break;
        }
        let places = n.at.len();
        const RUN: usize = 1 << 14;
        let first = super::raster::each(places.div_ceil(RUN), |k| {
            let mut room = Room::default();
            (k * RUN..((k + 1) * RUN).min(places)).filter(|a| !n.at[*a].is_empty()).filter_map(|a| n.best(a as u32, &mut room)).collect::<Vec<_>>()
        });
        let mut heap: BinaryHeap<Go> = first.into_iter().flatten().collect();
        // (one that cannot go now may once something round it has)
        let mut waits = vec![true; places];
        heap.iter().for_each(|g| waits[g.from as usize] = false);
        while left > target {
            let Some(go) = heap.pop() else { break };
            let (a, b) = (go.from, go.to);
            if n.at[a as usize].is_empty() {
                continue;
            }
            // (something round it has changed: costs only grow, so it is time enough to ask again when its turn comes)
            if n.turn[a as usize] != go.turn {
                let next = n.best(a, &mut room);
                waits[a as usize] = next.is_none();
                heap.extend(next);
                continue;
            }
            n.round(a, &mut room.near);
            let edge = room.near.iter().any(|x| x.1 == 1);
            let shared = room.near.iter().find(|x| x.0 == b).map_or(0, |x| x.1);
            if !n.may(a, b, shared, edge, &mut room.map, &mut room.other) {
                let next = n.best(a, &mut room).filter(|g| g.to != b);
                waits[a as usize] = next.is_none();
                heap.extend(next);
                continue;
            }
            for f in std::mem::take(&mut n.at[a as usize]) {
                let s = n.spots(f);
                if s.contains(&b) {
                    n.live[f as usize] = false;
                    left -= 1;
                    s.iter().filter(|p| **p != a).for_each(|p| n.at[*p as usize].retain(|x| *x != f));
                } else {
                    for v in &mut n.tris[f as usize] {
                        if let Some(m) = room.map.iter().find(|m| m.0 == *v) {
                            *v = m.1;
                        }
                    }
                    n.at[b as usize].push(f);
                }
            }
            let q = n.q[a as usize];
            n.q[b as usize].add(&q);
            n.round(b, &mut again);
            again.push((b, 0));
            for (p, _) in &again {
                n.turn[*p as usize] += 1;
                if waits[*p as usize] {
                    let next = n.best(*p, &mut room);
                    waits[*p as usize] = next.is_none();
                    heap.extend(next);
                }
            }
        }
    }
    let mut f = 0;
    for (k, p) in s.parts.iter_mut().enumerate() {
        let from = j.from[k] as u32;
        let count = p.tris.len();
        p.tris = (f..f + count).filter(|f| n.live[*f]).map(|f| n.tris[f].map(|v| v - from)).collect();
        f += count;
        ops::compact(p);
        if let Some(split) = hard[k] {
            ops::creased(p, if split { 50.0 } else { 180.0 });
        }
    }
    s.parts.retain(|p| !p.tris.is_empty());
}
