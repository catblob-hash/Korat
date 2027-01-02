//! Meshes made from nothing, from a picture's brightness and from a mask's outline.

use std::collections::HashMap;

use image::GrayImage;

use super::math::*;
use super::ops::{self, Quick};
use super::{Part, Scene};

type P2 = [f64; 2];

fn turn(a: P2, b: P2, c: P2) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}
fn area(p: &[P2]) -> f64 {
    (0..p.len()).map(|i| (p[i], p[(i + 1) % p.len()])).map(|(a, b)| a[0] * b[1] - b[0] * a[1]).sum::<f64>() / 2.0
}

/// A polygon cut into triangles, which go round as it does.
pub fn ears(p: &[[f32; 2]]) -> Vec<[u32; 3]> {
    let p: Vec<P2> = p.iter().map(|v| v.map(f64::from)).collect();
    clip(&p)
}

fn clip(p: &[P2]) -> Vec<[u32; 3]> {
    let n = p.len();
    let mut out = Vec::with_capacity(n.saturating_sub(2));
    if n < 3 {
        return out;
    }
    let s = if area(p) < 0.0 { -1.0 } else { 1.0 };
    let mut next: Vec<usize> = (0..n).map(|i| (i + 1) % n).collect();
    let mut prev: Vec<usize> = (0..n).map(|i| (i + n - 1) % n).collect();
    let bent = |a: usize, b: usize, c: usize| turn(p[a], p[b], p[c]) * s;
    // (only corners that turn in can lie in an ear)
    let mut deep: Vec<bool> = (0..n).map(|i| bent(prev[i], i, next[i]) <= 0.0).collect();
    let mut inner: Vec<usize> = (0..n).filter(|i| deep[*i]).collect();
    let (mut at, mut left, mut idle) = (0, n, 0);
    let mut plain = Vec::new();
    while left > 3 {
        let (a, c) = (prev[at], next[at]);
        let t = bent(a, at, c);
        let ear = t > 0.0 && !inner.iter().any(|&k| deep[k] && k != a && k != at && k != c && p[k] != p[a] && p[k] != p[at] && p[k] != p[c] && bent(a, at, k) >= 0.0 && bent(at, c, k) >= 0.0 && bent(c, a, k) >= 0.0);
        // (nothing is an ear any more — it crosses itself: the next corner that is not hollow goes, then any)
        if ear || t == 0.0 || (idle > left && t > 0.0) || idle > left * 2 {
            let cut = [a as u32, at as u32, c as u32];
            if t == 0.0 {
                plain.push(cut)
            } else {
                out.push(cut)
            }
            (next[a], prev[c]) = (c, a);
            deep[at] = false;
            for k in [a, c] {
                deep[k] = deep[k] && bent(prev[k], k, next[k]) <= 0.0;
            }
            left -= 1;
            idle = 0;
            if out.len() % 64 == 0 {
                inner.retain(|k| deep[*k]);
            }
            // (skipping one makes fewer slivers)
            at = next[c];
        } else {
            at = c;
            idle += 1;
        }
    }
    let (a, c) = (prev[at], next[at]);
    out.push([a as u32, at as u32, c as u32]);
    // (the corners on a straight line, put back into the face that has it: what is beside them has them too)
    if !plain.is_empty() {
        let round = |t: [u32; 3]| [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])];
        let mut edges: HashMap<(u32, u32), usize, Quick> = out.iter().enumerate().flat_map(|(i, t)| round(*t).map(|e| (e, i))).collect();
        for [a, at, c] in plain.into_iter().rev() {
            let Some(i) = edges.remove(&(a, c)) else {
                out.push([a, at, c]);
                continue;
            };
            let x = out[i].into_iter().find(|v| *v != a && *v != c).unwrap_or(a);
            out[i] = [a, at, x];
            out.push([at, c, x]);
            for (i, t) in [(i, [a, at, x]), (out.len() - 1, [at, c, x])] {
                round(t).into_iter().for_each(|e| {
                    edges.insert(e, i);
                });
            }
        }
    }
    out
}

/// An outline (counter-clockwise) with holes (clockwise) as one polygon, each hole reached by a cut there and back: its
/// corners as numbers of `all`.
fn bridged(all: &[P2], outer: &[u32], holes: &mut [Vec<u32>]) -> Vec<u32> {
    let mut ring = outer.to_vec();
    let at = |i: u32| all[i as usize];
    let right = |h: &[u32]| (0..h.len()).max_by(|a, b| at(h[*a])[0].total_cmp(&at(h[*b])[0])).unwrap_or(0);
    holes.sort_by(|a, b| at(b[right(b)])[0].total_cmp(&at(a[right(a)])[0]));
    for h in holes.iter() {
        let start = right(h);
        let m = at(h[start]);
        // (the edge first met going right from the hole's rightmost corner)
        let mut best: Option<(f64, usize)> = None;
        for i in 0..ring.len() {
            let (a, b) = (at(ring[i]), at(ring[(i + 1) % ring.len()]));
            // (one that goes up: the inside is on its left. A cut made before is there twice, and only so the right one)
            if a[1] >= b[1] || m[1] < a[1] || m[1] > b[1] {
                continue;
            }
            let x = a[0] + (m[1] - a[1]) / (b[1] - a[1]) * (b[0] - a[0]);
            if x >= m[0] && best.is_none_or(|(bx, _)| x < bx) {
                best = Some((x, if a[0] > b[0] { i } else { (i + 1) % ring.len() }));
            }
        }
        let Some((x, mut to)) = best else { continue };
        // (a corner in the way: the one at the flattest angle is seen)
        let (hit, end) = ([x, m[1]], at(ring[to]));
        let s = turn(m, hit, end).signum();
        let slope = |p: P2| ((p[1] - m[1]).abs() / (p[0] - m[0]).max(1e-12), p[0]);
        let first = to;
        let mut flat = (f64::INFINITY, 0.0);
        for (i, k) in ring.iter().enumerate() {
            let p = at(*k);
            let inside = p[0] >= m[0] && turn(m, hit, p) * s >= 0.0 && turn(hit, end, p) * s >= 0.0 && turn(end, m, p) * s >= 0.0;
            if inside && p != m && s != 0.0 {
                let (a, b) = (at(ring[(i + ring.len() - 1) % ring.len()]), at(ring[(i + 1) % ring.len()]));
                // (seen from inside the corner)
                let open = if turn(a, p, b) >= 0.0 { turn(p, m, a) >= 0.0 && turn(p, b, m) >= 0.0 } else { !(turn(p, m, b) > 0.0 && turn(p, a, m) > 0.0) };
                let v = slope(p);
                if (open || i == first) && (v.0 < flat.0 || (v.0 == flat.0 && v.1 < flat.1)) {
                    (flat, to) = (v, i);
                }
            }
        }
        let mut cut: Vec<u32> = (0..=h.len()).map(|k| h[(start + k) % h.len()]).collect();
        cut.push(ring[to]);
        ring.splice(to + 1..to + 1, cut);
    }
    ring
}

/// Drops the corners of a closed line that change it by less than `off`.
fn plainer(p: &[P2], off: f64) -> Vec<P2> {
    if p.len() < 4 || off <= 0.0 {
        return p.to_vec();
    }
    let far = |a: P2, b: P2, q: P2| {
        let d = [b[0] - a[0], b[1] - a[1]];
        let l = d[0].hypot(d[1]);
        if l < 1e-12 { (q[0] - a[0]).hypot(q[1] - a[1]) } else { turn(a, b, q).abs() / l }
    };
    let n = p.len();
    let mid = (0..n).max_by(|a, b| (p[*a][0] - p[0][0]).hypot(p[*a][1] - p[0][1]).total_cmp(&(p[*b][0] - p[0][0]).hypot(p[*b][1] - p[0][1]))).unwrap_or(0);
    let mut keep = vec![false; n + 1];
    (keep[0], keep[mid]) = (true, true);
    let mut todo = vec![(0, mid), (mid, n)];
    while let Some((a, b)) = todo.pop() {
        let Some((d, k)) = (a + 1..b).map(|k| (far(p[a], p[b % n], p[k]), k)).max_by(|x, y| x.0.total_cmp(&y.0)) else { continue };
        if d > off {
            keep[k] = true;
            todo.extend([(a, k), (k, b)]);
        }
    }
    (0..n).filter(|i| keep[*i]).map(|i| p[i]).collect()
}

/// Evens out the steps a hard mask's outline has from its pixels.
fn even(mut p: Vec<P2>) -> Vec<P2> {
    for _ in 0..2 {
        let n = p.len();
        p = (0..n).map(|i| (p[(i + n - 1) % n], p[i], p[(i + 1) % n])).map(|(a, b, c)| [(a[0] + 2.0 * b[0] + c[0]) / 4.0, (a[1] + 2.0 * b[1] + c[1]) / 4.0]).collect();
    }
    p
}

/// The outlines of what is white in a mask, inside on their left (Y up): round what is there counter-clockwise, round
/// holes clockwise.
fn outlines(m: &GrayImage) -> Vec<Vec<P2>> {
    let (w, h) = (m.width() as i64, m.height() as i64);
    let v = |x: i64, y: i64| if x < 0 || y < 0 || x >= w || y >= h { 0.0 } else { f64::from(m.get_pixel(x as u32, y as u32)[0]) };
    const HALF: f64 = 127.5;
    // (an edge between two pixels: the first of them, and whether it goes down)
    type Edge = (i64, i64, bool);
    let mut next: HashMap<Edge, Edge, Quick> = HashMap::with_hasher(Quick);
    let mut order = Vec::new();
    for y in -1..h {
        for x in -1..w {
            let bits = [(x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1)].iter().enumerate().fold(0, |b, (i, (x, y))| b | usize::from(v(*x, *y) > HALF) << i);
            let (t, r, b, l) = ((x, y, false), (x + 1, y, true), (x, y + 1, false), (x, y, true));
            let ways: &[(Edge, Edge)] = &match bits {
                1 => vec![(l, t)],
                2 => vec![(t, r)],
                4 => vec![(r, b)],
                8 => vec![(b, l)],
                3 => vec![(l, r)],
                6 => vec![(t, b)],
                12 => vec![(r, l)],
                9 => vec![(b, t)],
                14 => vec![(t, l)],
                13 => vec![(r, t)],
                11 => vec![(b, r)],
                7 => vec![(l, b)],
                5 => vec![(l, t), (r, b)],
                10 => vec![(t, r), (b, l)],
                _ => continue,
            };
            for (a, b) in ways {
                next.insert(*a, *b);
                order.push(*a);
            }
        }
    }
    let spot = |(x, y, down): Edge| -> P2 {
        let (a, b) = (v(x, y), if down { v(x, y + 1) } else { v(x + 1, y) });
        let t = ((HALF - a) / (b - a)).clamp(0.02, 0.98);
        let (px, py) = if down { (x as f64, y as f64 + t) } else { (x as f64 + t, y as f64) };
        [px + 0.5, h as f64 - (py + 0.5)]
    };
    let mut out = Vec::new();
    for start in order {
        let (mut at, mut ring) = (start, Vec::new());
        while let Some(to) = next.remove(&at) {
            ring.push(spot(at));
            at = to;
        }
        if ring.len() >= 3 {
            out.push(ring);
        }
    }
    out
}

/// A mask's shape made solid: its longer side `size`, this deep (metres), corners closer to a line than `off` pixels
/// dropped. Its UVs are the mask's picture seen from the front.
pub fn extrude(m: &GrayImage, size: f32, depth: f32, off: f32) -> Result<Scene, String> {
    let (w, h) = (f64::from(m.width()), f64::from(m.height()));
    // (specks of a few pixels are not shapes)
    let mut rings: Vec<Vec<P2>> = outlines(m).into_iter().filter(|r| area(r).abs() > 8.0).map(|r| plainer(&even(r), f64::from(off))).filter(|r| r.len() >= 3).collect();
    let (outer, inner): (Vec<_>, Vec<_>) = rings.drain(..).partition(|r| area(r) > 0.0);
    if outer.is_empty() {
        return Err("遮罩里没有白的地方".into());
    }
    let within = |r: &[P2], p: P2| {
        (0..r.len()).fold(false, |on, i| {
            let (a, b) = (r[i], r[(i + 1) % r.len()]);
            on ^ ((a[1] > p[1]) != (b[1] > p[1]) && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0])
        })
    };
    let mut holes: Vec<Vec<Vec<P2>>> = vec![Vec::new(); outer.len()];
    for r in inner {
        let of = (0..outer.len()).filter(|k| within(&outer[*k], r[0])).min_by(|a, b| area(&outer[*a]).total_cmp(&area(&outer[*b])));
        if let Some(k) = of {
            holes[k].push(r);
        }
    }
    let k = f64::from(size) / w.max(h);
    let mut p = Part::default();
    for (o, hs) in outer.iter().zip(&holes) {
        let mut all: Vec<P2> = Vec::new();
        let mut put = |r: &[P2]| -> Vec<u32> {
            let from = all.len() as u32;
            all.extend(r);
            (from..all.len() as u32).collect()
        };
        let o = put(o);
        let mut hs: Vec<Vec<u32>> = hs.iter().map(|r| put(r)).collect();
        let walls: Vec<Vec<u32>> = std::iter::once(o.clone()).chain(hs.iter().cloned()).collect();
        let ring = bridged(&all, &o, &mut hs);
        let flat: Vec<P2> = ring.iter().map(|i| all[*i as usize]).collect();
        let cut: Vec<[u32; 3]> = clip(&flat).into_iter().map(|t| t.map(|i| ring[i as usize])).collect();
        let (n, from) = (all.len() as u32, p.pos.len() as u32);
        for z in [depth / 2.0, -depth / 2.0] {
            p.pos.extend(all.iter().map(|q| [((q[0] - w / 2.0) * k) as f32, (q[1] * k) as f32, z]));
            p.uv.extend(all.iter().map(|q| [(q[0] / w) as f32, (1.0 - q[1] / h) as f32]));
        }
        p.tris.extend(cut.iter().map(|t| t.map(|i| from + i)));
        p.tris.extend(cut.iter().map(|t| [from + n + t[0], from + n + t[2], from + n + t[1]]));
        for r in walls {
            for i in 0..r.len() {
                let (a, b) = (from + r[i], from + r[(i + 1) % r.len()]);
                p.tris.extend([[a, a + n, b + n], [a, b + n, b]]);
            }
        }
    }
    let low = Bounds::of(&p.pos).lo[1];
    p.pos.iter_mut().for_each(|v| v[1] -= low);
    ops::creased(&mut p, 35.0);
    Ok(Scene::of(p))
}

/// A relief of a picture's brightness: its longer side `size`, white this high over black, on a slab this thick (0: only
/// the face, open behind), `points` corners along the longer side. It stands upright, its face to the front.
pub fn relief(m: &GrayImage, size: f32, high: f32, slab: f32, points: usize) -> Scene {
    let (w, h) = m.dimensions();
    let most = w.max(h);
    let n = points.clamp(2, 2048) as u32;
    let (nx, ny) = (((n * w) as f32 / most as f32).round().max(2.0) as u32, ((n * h) as f32 / most as f32).round().max(2.0) as u32);
    // (each corner the mean of the pixels it stands for)
    let mean = |x: u32, y: u32| -> f32 {
        let span = |i: u32, n: u32, of: u32| {
            let (c, r) = (i as f32 * (of - 1) as f32 / (n - 1) as f32, of as f32 / n as f32 / 2.0);
            (((c - r).ceil().max(0.0)) as u32, ((c + r).floor() as u32).min(of - 1), c)
        };
        let ((x0, x1, cx), (y0, y1, cy)) = (span(x, nx, w), span(y, ny, h));
        if x1 <= x0 || y1 <= y0 {
            let (fx, fy) = (cx.fract(), cy.fract());
            let at = |x: u32, y: u32| f32::from(m.get_pixel(x.min(w - 1), y.min(h - 1))[0]);
            let (ix, iy) = (cx as u32, cy as u32);
            return ((at(ix, iy) * (1.0 - fx) + at(ix + 1, iy) * fx) * (1.0 - fy) + (at(ix, iy + 1) * (1.0 - fx) + at(ix + 1, iy + 1) * fx) * fy) / 255.0;
        }
        let sum: f32 = (y0..=y1).flat_map(|y| (x0..=x1).map(move |x| (x, y))).map(|(x, y)| f32::from(m.get_pixel(x, y)[0])).sum();
        sum / ((x1 - x0 + 1) * (y1 - y0 + 1)) as f32 / 255.0
    };
    let k = size / most as f32;
    let (sw, sh) = (w as f32 * k, h as f32 * k);
    let mut p = Part::default();
    for y in 0..ny {
        for x in 0..nx {
            let (u, v) = (x as f32 / (nx - 1) as f32, y as f32 / (ny - 1) as f32);
            p.pos.push([(u - 0.5) * sw, (1.0 - v) * sh, slab + mean(x, y) * high]);
            p.uv.push([u, v]);
        }
    }
    let at = |x: u32, y: u32| y * nx + x;
    for y in 0..ny - 1 {
        for x in 0..nx - 1 {
            let (a, b, c, d) = (at(x, y), at(x + 1, y), at(x, y + 1), at(x + 1, y + 1));
            p.tris.extend([[a, c, b], [b, c, d]]);
        }
    }
    if slab > 0.0 {
        // (round the edge, counter-clockwise from the front, then the back)
        let ring: Vec<u32> = (0..nx - 1).map(|x| at(x, ny - 1)).chain((1..ny).rev().map(|y| at(nx - 1, y))).chain((1..nx).rev().map(|x| at(x, 0))).chain((0..ny - 1).map(|y| at(0, y))).collect();
        let from = p.pos.len() as u32;
        for i in &ring {
            let v = p.pos[*i as usize];
            p.pos.push([v[0], v[1], 0.0]);
            p.uv.push(p.uv[*i as usize]);
        }
        let n = ring.len() as u32;
        for i in 0..n {
            let j = (i + 1) % n;
            let (a, b) = (ring[i as usize], ring[j as usize]);
            p.tris.extend([[a, from + i, from + j], [a, from + j, b]]);
        }
        let mid = p.pos.len() as u32;
        p.pos.push([0.0, sh / 2.0, 0.0]);
        p.uv.push([0.5, 0.5]);
        p.tris.extend((0..n).map(|i| [mid, from + (i + 1) % n, from + i]));
    }
    ops::creased(&mut p, 60.0);
    Scene::of(p)
}

/// The shapes [`shape`] makes.
pub const SHAPES: [&str; 6] = ["立方体", "球体", "圆柱体", "圆锥体", "圆环体", "平面"];

/// A basic shape (a number of `SHAPES`), this wide, high and deep, on the floor; `n` sides round it.
pub fn shape(kind: usize, size: V3, n: usize) -> Scene {
    let n = n.clamp(3, 512) as u32;
    let mut p = Part::default();
    // (a sheet of (a+1)×(b+1) corners, by where each is and faces)
    let sheet = |p: &mut Part, a: u32, b: u32, f: &dyn Fn(f32, f32) -> (V3, V3)| {
        let from = p.pos.len() as u32;
        for j in 0..=b {
            for i in 0..=a {
                let (u, v) = (i as f32 / a as f32, j as f32 / b as f32);
                let (at, to) = f(u, v);
                p.pos.push(at);
                p.normals.push(unit(to));
                p.uv.push([u, v]);
            }
        }
        let at = |i: u32, j: u32| from + j * (a + 1) + i;
        for j in 0..b {
            for i in 0..a {
                p.tris.extend([[at(i, j), at(i, j + 1), at(i + 1, j)], [at(i + 1, j), at(i, j + 1), at(i + 1, j + 1)]]);
            }
        }
    };
    let round = |u: f32| (u * std::f32::consts::TAU).sin_cos();
    let disc = |p: &mut Part, y: f32, up: f32| {
        let from = p.pos.len() as u32;
        for i in 0..=n {
            let (s, c) = round(i as f32 / n as f32);
            p.pos.push(if i == n { [0.0, y, 0.0] } else { [-s * 0.5, y, -c * 0.5] });
            p.normals.push([0.0, up, 0.0]);
            p.uv.push(if i == n { [0.5, 0.5] } else { [0.5 - s * 0.5, 0.5 - c * up * 0.5] });
        }
        p.tris.extend((0..n).map(|i| if up > 0.0 { [from + n, from + i, from + (i + 1) % n] } else { [from + n, from + (i + 1) % n, from + i] }));
    };
    match kind {
        0 => {
            for (axis, s) in [(2, 1.0), (0, 1.0), (2, -1.0), (0, -1.0)] {
                sheet(&mut p, 1, 1, &|u, v| {
                    let (a, y) = ((u - 0.5) * s, 0.5 - v);
                    if axis == 2 { ([a, y, 0.5 * s], [0.0, 0.0, s]) } else { ([0.5 * s, y, -a], [s, 0.0, 0.0]) }
                });
            }
            for s in [1.0, -1.0] {
                sheet(&mut p, 1, 1, &|u, v| ([u - 0.5, 0.5 * s, (v - 0.5) * s], [0.0, s, 0.0]));
            }
        }
        1 => sheet(&mut p, n, n.div_ceil(2).max(2), &|u, v| {
            let ((s, c), (t, y)) = (round(u), (v * std::f32::consts::PI).sin_cos());
            let at = [-s * t, y, -c * t];
            (mul(at, 0.5), at)
        }),
        2 => {
            sheet(&mut p, n, 1, &|u, v| {
                let (s, c) = round(u);
                ([-s * 0.5, 0.5 - v, -c * 0.5], [-s, 0.0, -c])
            });
            disc(&mut p, 0.5, 1.0);
            disc(&mut p, -0.5, -1.0);
        }
        3 => {
            sheet(&mut p, n, 1, &|u, v| {
                let (s, c) = round(u);
                ([-s * 0.5 * v, 0.5 - v, -c * 0.5 * v], [-s, 0.5, -c])
            });
            disc(&mut p, -0.5, -1.0);
        }
        4 => {
            // (lying flat; its tube a quarter of its width)
            sheet(&mut p, n, n.div_ceil(2).max(3), &|u, v| {
                let ((s, c), (t, y)) = (round(u), round(v));
                let to = [-s * -y, t, -c * -y];
                (add([-s * 0.375, 0.0, -c * 0.375], mul(to, 0.125)), to)
            });
            ops::place(&mut p, &scaled([1.0, 4.0, 1.0]));
        }
        _ => sheet(&mut p, 1, 1, &|u, v| ([u - 0.5, 0.0, v - 0.5], [0.0, 1.0, 0.0])),
    }
    // (a sheet closes where its ends meet: exactly)
    let snap = |v: f32| if v.abs() < 1e-6 { 0.0 } else { (v * 1e6).round() / 1e6 };
    p.pos.iter_mut().for_each(|v| *v = v.map(snap));
    p.tris.retain(|t| {
        let [a, b, c] = t.map(|i| p.pos[i as usize]);
        len(cross(sub(b, a), sub(c, a))) > 1e-12
    });
    let mut s = Scene::of(p);
    let high = if kind == 5 { 1.0 } else { size[1] };
    ops::transform(&mut s, &scaled([size[0], high, size[2]].map(|v| v.max(1e-6))));
    let low = s.bounds().lo[1];
    ops::transform(&mut s, &moved([0.0, -low, 0.0]));
    s
}
