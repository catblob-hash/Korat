//! Pictures of a scene, drawn here (no GPU): the same on every machine, off any thread. Two by two points a pixel; each
//! tile of the picture finds the nearest face at each point first, then works out the colour of what is seen, once.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use image::{Rgba, RgbaImage};

use super::math::*;
use super::{Alpha, Material, Scene};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Shade {
    #[default]
    Textured,
    /// Plain grey, to see the shape.
    Clay,
    /// Which way it faces, from the camera: right red, up green, towards it blue.
    Normal,
    /// Near white, far dark.
    Depth,
    /// Clay with its edges.
    Wire,
    /// White where something is.
    Mask,
}

/// Where it is looked at from, in degrees: yaw 0 is its front, 90 from the right of who sees that; pitch above 0 looks
/// down on it. At zoom 1 the whole of it fits however it is turned; `pan` moves the picture, by shares of its shorter side.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct View {
    pub yaw: f32,
    pub pitch: f32,
    pub zoom: f32,
    pub pan: [f32; 2],
    pub shade: Shade,
    /// No perspective.
    pub flat: bool,
    /// How many stops brighter than its look (a panorama of light alone).
    pub ev: f32,
}

impl Default for View {
    fn default() -> Self {
        View { yaw: 35.0, pitch: 18.0, zoom: 1.0, pan: [0.0; 2], shade: Shade::Textured, flat: false, ev: 0.0 }
    }
}

/// How wide the camera sees (degrees).
const WIDE: f32 = 30.0;

/// What the camera is set for: a ball round what is drawn, so that turning it never cuts it off.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ball {
    pub middle: V3,
    pub reach: f32,
}

impl Ball {
    /// Round the middle of a box, as far as the points in it go (none: as the box does).
    pub fn of<'a>(b: &Bounds, points: impl IntoIterator<Item = &'a V3>) -> Ball {
        let middle = b.middle();
        let far = points.into_iter().map(|p| sub(*p, middle)).map(|d| dot(d, d)).fold(0f32, f32::max).sqrt();
        Ball { middle, reach: if far > 0.0 { far } else { len(b.size()) / 2.0 } }
    }
}

/// Where points land in the picture.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub right: V3,
    pub up: V3,
    /// Towards the camera.
    pub back: V3,
    middle: V3,
    far: f32,
    /// Pixels a metre at the middle's distance.
    pub scale: f32,
    centre: [f32; 2],
    flat: bool,
}

impl Camera {
    pub fn of(v: &View, b: &Ball, w: f32, h: f32) -> Camera {
        let ((sy, cy), (sp, cp)) = (v.yaw.to_radians().sin_cos(), v.pitch.clamp(-90.0, 90.0).to_radians().sin_cos());
        let back = [sy * cp, sp, cy * cp];
        let right = [cy, 0.0, -sy];
        let r = b.reach.max(1e-9);
        let least = w.min(h);
        let (s, c) = (WIDE.to_radians() / 2.0).sin_cos();
        // (a ball round it touches the picture's edges, less a little)
        let half = least / 2.0 * 0.97 * v.zoom.max(1e-3);
        let far = r / s;
        let scale = if v.flat { half / r } else { half * c / s / far };
        Camera { right, up: cross(back, right), back, middle: b.middle, far, scale, centre: [w / 2.0 + v.pan[0] * least, h / 2.0 + v.pan[1] * least], flat: v.flat }
    }
    /// Along the picture's right, its up and towards the camera, from the middle.
    pub fn seen(&self, p: V3) -> V3 {
        let d = sub(p, self.middle);
        [dot(d, self.right), dot(d, self.up), dot(d, self.back)]
    }
    /// The pixel, and how much larger things are there than at the middle's distance.
    pub fn spot(&self, s: V3) -> (f32, f32, f32) {
        let k = if self.flat { 1.0 } else { self.far / (self.far - s[2]).max(self.far * 1e-3) };
        (self.centre[0] + s[0] * self.scale * k, self.centre[1] - s[1] * self.scale * k, k)
    }
    /// Whether it is behind the camera, or all but in it.
    pub fn behind(&self, s: V3) -> bool {
        !self.flat && s[2] > self.far * 0.98
    }
    /// How far a small step from a point (which is `near`) goes in the picture.
    pub fn slide(&self, s: V3, near: f32, step: V3) -> (f32, f32) {
        let k = self.scale * near;
        // (a step towards the camera moves it off the middle)
        let out = if self.flat { 0.0 } else { step[2] * near / self.far };
        ((step[0] + s[0] * out) * k, -(step[1] + s[1] * out) * k)
    }
}

// ---------------------------------------------------------------- pictures on surfaces

fn light() -> &'static [f32; 256] {
    static T: OnceLock<[f32; 256]> = OnceLock::new();
    T.get_or_init(|| std::array::from_fn(|i| super::obj::linear(i as f32 / 255.0)))
}

/// 0–1 linear as a screen's byte.
fn byte(v: f32) -> u8 {
    static T: OnceLock<Vec<u8>> = OnceLock::new();
    let t = T.get_or_init(|| (0..=4096).map(|i| (super::obj::screen(i as f32 / 4096.0) * 255.0).round() as u8).collect());
    // (dark shades lie close: worked out)
    if v < 0.02 { (super::obj::screen(v.max(0.0)) * 255.0).round() as u8 } else { t[(v.min(1.0) * 4096.0).round() as usize] }
}

/// A picture at a place of it (it repeats), between its pixels; its colours made linear, or as they are.
pub fn sample(t: &RgbaImage, uv: [f32; 2], color: bool) -> [f32; 4] {
    let (w, h) = (t.width() as i32, t.height() as i32);
    let at = |v: f32, n: i32| {
        let x = (v - v.floor()) * n as f32 - 0.5;
        let i = x.floor();
        ((i as i32).rem_euclid(n), (i as i32 + 1).rem_euclid(n), x - i)
    };
    if !uv[0].is_finite() || !uv[1].is_finite() {
        return [1.0; 4];
    }
    let ((x0, x1, fx), (y0, y1, fy)) = (at(uv[0], w), at(uv[1], h));
    let raw = t.as_raw();
    let lut = light();
    let mut out = [0.0; 4];
    for (x, y, k) in [(x0, y0, (1.0 - fx) * (1.0 - fy)), (x1, y0, fx * (1.0 - fy)), (x0, y1, (1.0 - fx) * fy), (x1, y1, fx * fy)] {
        let i = (y * w + x) as usize * 4;
        let p = &raw[i..i + 4];
        for c in 0..3 {
            out[c] += k * if color { lut[p[c] as usize] } else { f32::from(p[c]) / 255.0 };
        }
        out[3] += k * f32::from(p[3]) / 255.0;
    }
    out
}

/// A picture at half its size.
pub fn half(a: &RgbaImage) -> RgbaImage {
    let (w, h) = a.dimensions();
    let (raw, stride) = (a.as_raw(), w as usize * 4);
    RgbaImage::from_fn((w / 2).max(1), (h / 2).max(1), |x, y| {
        let (x0, y0) = ((x * 2).min(w - 1) as usize, (y * 2).min(h - 1) as usize);
        let (x1, y1) = ((x * 2 + 1).min(w - 1) as usize, (y * 2 + 1).min(h - 1) as usize);
        let p = |x: usize, y: usize, c: usize| u32::from(raw[y * stride + x * 4 + c]);
        Rgba(std::array::from_fn(|c| ((p(x0, y0, c) + p(x1, y0, c) + p(x0, y1, c) + p(x1, y1, c) + 2) / 4) as u8))
    })
}

// ---------------------------------------------------------------- the picture

/// Points a pixel, each way.
const FINE: usize = 2;
/// A tile's side in points.
const TILE: usize = 64;
/// Steps between two points that corners snap to.
const SNAP: f32 = 256.0;

#[derive(Clone, Copy)]
struct Corner {
    x: i32,
    y: i32,
    /// How near (larger is nearer): it runs evenly over the picture.
    near: f32,
    /// 1 over the distance, for what runs evenly over the face.
    even: f32,
}

struct Texs<'a> {
    base: Option<&'a [RgbaImage]>,
    normal: Option<&'a [RgbaImage]>,
    metal: Option<&'a [RgbaImage]>,
    glow: Option<&'a [RgbaImage]>,
}

struct Scenery<'a> {
    s: &'a Scene,
    cam: Camera,
    shade: Shade,
    corners: Vec<Vec<Corner>>,
    texs: Vec<Texs<'a>>,
    plain: Material,
    /// The first face of each part among all.
    first: Vec<usize>,
    /// The nearest and farthest of it.
    depth: (f32, f32),
}

pub fn threads() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get()).min(16)
}

/// `f` of each of 0..n, on all cores, in order.
pub fn each<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let many = threads().min(n);
    if many <= 1 {
        return (0..n).map(f).collect();
    }
    let next = AtomicUsize::new(0);
    let out: Mutex<Vec<(usize, T)>> = Mutex::new(Vec::with_capacity(n));
    std::thread::scope(|s| {
        for _ in 0..many {
            s.spawn(|| {
                let mut mine = Vec::new();
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    mine.push((i, f(i)));
                }
                out.lock().unwrap_or_else(|p| p.into_inner()).extend(mine);
            });
        }
    });
    let mut out = out.into_inner().unwrap_or_else(|p| p.into_inner());
    out.sort_by_key(|x| x.0);
    out.into_iter().map(|x| x.1).collect()
}

/// A picture of a scene over nothing (clear where nothing is).
pub fn render(s: &Scene, v: &View, w: u32, h: u32) -> RgbaImage {
    render_in(s, v, &s.ball(), w, h)
}

/// The same with the camera set for a ball of one's own (so that what moves does not make the picture jump).
pub fn render_in(s: &Scene, v: &View, b: &Ball, w: u32, h: u32) -> RgbaImage {
    let (w, h) = (w.clamp(1, 8192), h.clamp(1, 8192));
    let (fw, fh) = (w as usize * FINE, h as usize * FINE);
    let cam = Camera::of(v, b, fw as f32, fh as f32);
    const RUN: usize = 1 << 15;
    let mut depth = (f32::NEG_INFINITY, f32::INFINITY);
    let mut corners = Vec::new();
    for p in &s.parts {
        let made = each(p.pos.len().div_ceil(RUN), |k| {
            let mut d = (f32::NEG_INFINITY, f32::INFINITY);
            let v: Vec<Corner> = p.pos[k * RUN..((k + 1) * RUN).min(p.pos.len())]
                .iter()
                .map(|p| {
                    let at = cam.seen(*p);
                    d = (d.0.max(at[2]), d.1.min(at[2]));
                    let (x, y, k) = cam.spot(at);
                    let snap = |v: f32| (v * SNAP).round().clamp(-5e8, 5e8) as i32;
                    Corner { x: snap(x), y: snap(y), near: if cam.flat { at[2] } else { k }, even: k }
                })
                .collect();
            (v, d)
        });
        let mut all = Vec::with_capacity(p.pos.len());
        for (v, d) in made {
            all.extend(v);
            depth = (depth.0.max(d.0), depth.1.min(d.1));
        }
        corners.push(all);
    }
    let color = matches!(v.shade, Shade::Textured);
    let get = |t: Option<usize>, on: bool| t.filter(|_| on).and_then(|t| s.images[t].sizes().ok());
    let mut texs: Vec<Texs<'_>> = s.materials.iter().map(|m| Texs { base: get(m.base_tex, true), normal: get(m.normal_tex, color || v.shade == Shade::Normal), metal: get(m.metal_tex, color), glow: get(m.glow_tex, color) }).collect();
    texs.push(Texs { base: None, normal: None, metal: None, glow: None });
    let mut first = vec![0];
    s.parts.iter().for_each(|p| first.push(first.last().unwrap() + p.tris.len()));
    let sc = Scenery { s, cam, shade: v.shade, corners, texs, plain: Material::default(), first, depth };
    // (which faces touch which tile)
    let (tw, th) = (fw.div_ceil(TILE), fh.div_ceil(TILE));
    let total = *sc.first.last().unwrap();
    let bins = each(total.div_ceil(RUN), |k| {
        let mut b: Vec<Vec<u32>> = vec![Vec::new(); tw * th];
        let mut part = sc.first.partition_point(|f| *f <= k * RUN) - 1;
        for f in k * RUN..((k + 1) * RUN).min(total) {
            while f >= sc.first[part + 1] {
                part += 1;
            }
            let c = sc.s.parts[part].tris[f - sc.first[part]].map(|i| sc.corners[part][i as usize]);
            let span = |a: i32, b: i32, c: i32, n: usize| {
                // (the points it can cover: their middles are half a step in)
                let lo = (a.min(b).min(c) - SNAP as i32 / 2).div_euclid(SNAP as i32) + i32::from((a.min(b).min(c) - SNAP as i32 / 2).rem_euclid(SNAP as i32) > 0);
                let hi = (a.max(b).max(c) - SNAP as i32 / 2).div_euclid(SNAP as i32);
                (lo.max(0), hi.min(n as i32 - 1))
            };
            let ((x0, x1), (y0, y1)) = (span(c[0].x, c[1].x, c[2].x, fw), span(c[0].y, c[1].y, c[2].y, fh));
            if x0 > x1 || y0 > y1 {
                continue;
            }
            for y in y0 as usize / TILE..=y1 as usize / TILE {
                for x in x0 as usize / TILE..=x1 as usize / TILE {
                    b[y * tw + x].push(f as u32);
                }
            }
        }
        b
    });
    let tiles = each(tw * th, |t| {
        let faces = bins.iter().flat_map(|b| b[t].iter().copied());
        sc.tile((t % tw * TILE, t / tw * TILE), faces)
    });
    let mut out = RgbaImage::new(w, h);
    let side = TILE / FINE;
    let raw: &mut [u8] = &mut out;
    for (t, px) in tiles.into_iter().enumerate() {
        let Some(px) = px else { continue };
        let (x0, y0) = (t % tw * side, t / tw * side);
        let wide = side.min(w as usize - x0);
        for y in 0..side.min(h as usize - y0) {
            let to = ((y0 + y) * w as usize + x0) * 4;
            raw[to..to + wide * 4].copy_from_slice(px[y * side..y * side + wide].as_flattened());
        }
    }
    out
}

/// A face as its tile goes over it: its corners, round so that its area is above 0.
struct Face {
    c: [Corner; 3],
    ids: [u32; 3],
    area: i64,
    part: usize,
}

impl Face {
    fn edges(&self, x: i64, y: i64) -> [i64; 3] {
        let e = |a: &Corner, b: &Corner| (i64::from(b.x) - i64::from(a.x)) * (y - i64::from(a.y)) - (i64::from(b.y) - i64::from(a.y)) * (x - i64::from(a.x));
        [e(&self.c[1], &self.c[2]), e(&self.c[2], &self.c[0]), e(&self.c[0], &self.c[1])]
    }
    /// How much each corner counts at a point, over the face (not over the picture).
    fn shares(&self, x: i64, y: i64) -> [f32; 3] {
        let e = self.edges(x, y);
        let k: [f32; 3] = std::array::from_fn(|i| e[i] as f32 * self.c[i].even);
        let sum = k[0] + k[1] + k[2];
        if sum > 0.0 { k.map(|v| v / sum) } else { [1.0, 0.0, 0.0] }
    }
}

fn blend<const N: usize>(v: &[[f32; N]], ids: [u32; 3], k: [f32; 3]) -> [f32; N] {
    let [a, b, c] = ids.map(|i| v[i as usize]);
    std::array::from_fn(|i| a[i] * k[0] + b[i] * k[1] + c[i] * k[2])
}

impl Scenery<'_> {
    fn face(&self, f: u32) -> Option<Face> {
        let part = self.first.partition_point(|x| *x <= f as usize) - 1;
        let mut ids = self.s.parts[part].tris[f as usize - self.first[part]];
        let mut c = ids.map(|i| self.corners[part][i as usize]);
        let area = |c: &[Corner; 3]| (i64::from(c[1].x) - i64::from(c[0].x)) * (i64::from(c[2].y) - i64::from(c[0].y)) - (i64::from(c[1].y) - i64::from(c[0].y)) * (i64::from(c[2].x) - i64::from(c[0].x));
        let mut a = area(&c);
        if a < 0 {
            c.swap(1, 2);
            ids.swap(1, 2);
            a = -a;
        }
        (a > 0).then_some(Face { c, ids, area: a, part })
    }

    fn material(&self, part: usize) -> (&Material, &Texs<'_>) {
        match self.s.parts[part].material {
            Some(m) => (&self.s.materials[m], &self.texs[m]),
            None => (&self.plain, self.texs.last().unwrap()),
        }
    }

    /// Goes over the points of a tile a face covers: `hit(point, how near, x, y)`.
    fn over(&self, f: &Face, at: (usize, usize), mut hit: impl FnMut(usize, f32, i64, i64)) {
        const S: i64 = SNAP as i64;
        let reach = |a: i32, b: i32, c: i32, from: usize| {
            let (lo, hi) = (i64::from(a.min(b).min(c)), i64::from(a.max(b).max(c)));
            let from = from as i64;
            (((lo - S / 2).div_euclid(S)).max(from), ((hi - S / 2).div_euclid(S)).min(from + TILE as i64 - 1))
        };
        let ((x0, x1), (y0, y1)) = (reach(f.c[0].x, f.c[1].x, f.c[2].x, at.0), reach(f.c[0].y, f.c[1].y, f.c[2].y, at.1));
        if x0 > x1 || y0 > y1 {
            return;
        }
        let mid = |v: i64| v * S + S / 2;
        let mut row = f.edges(mid(x0), mid(y0));
        let dx: [i64; 3] = std::array::from_fn(|i| -(i64::from(f.c[(i + 2) % 3].y) - i64::from(f.c[(i + 1) % 3].y)) * S);
        let dy: [i64; 3] = std::array::from_fn(|i| (i64::from(f.c[(i + 2) % 3].x) - i64::from(f.c[(i + 1) % 3].x)) * S);
        let k = 1.0 / f.area as f32;
        let (n0, d1, d2) = (f.c[0].near, (f.c[1].near - f.c[0].near) * k, (f.c[2].near - f.c[0].near) * k);
        for y in y0..=y1 {
            let mut e = row;
            for x in x0..=x1 {
                if (e[0] | e[1] | e[2]) >= 0 {
                    hit((y as usize - at.1) * TILE + x as usize - at.0, n0 + e[1] as f32 * d1 + e[2] as f32 * d2, mid(x), mid(y));
                }
                (0..3).for_each(|i| e[i] += dx[i]);
            }
            (0..3).for_each(|i| row[i] += dy[i]);
        }
    }

    /// The pixels of a tile (none: nothing is in it).
    fn tile(&self, at: (usize, usize), faces: impl Iterator<Item = u32>) -> Option<Vec<[u8; 4]>> {
        const NONE: u32 = u32::MAX;
        let mut near = vec![f32::NEG_INFINITY; TILE * TILE];
        let mut seen = vec![NONE; TILE * TILE];
        let mut clear: Vec<(f32, Face)> = Vec::new();
        let mut any = false;
        let colored = self.shade == Shade::Textured;
        for id in faces {
            let Some(f) = self.face(id) else { continue };
            any = true;
            let (m, t) = self.material(f.part);
            match m.alpha {
                Alpha::Blend if colored => {
                    clear.push((f.c.iter().map(|c| c.near).sum(), f));
                    continue;
                }
                Alpha::Cut(least) if t.base.is_some() && !self.s.parts[f.part].uv.is_empty() => {
                    let (uv, tex) = (&self.s.parts[f.part].uv, &t.base.unwrap()[0]);
                    self.over(&f, at, |i, n, x, y| {
                        if n > near[i] && sample(tex, blend(uv, f.ids, f.shares(x, y)), false)[3] * m.base[3] >= least {
                            (near[i], seen[i]) = (n, id);
                        }
                    });
                }
                _ => self.over(&f, at, |i, n, _, _| {
                    if n > near[i] {
                        (near[i], seen[i]) = (n, id);
                    }
                }),
            }
        }
        if !any {
            return None;
        }
        // (what is seen, in colours already times how much is there)
        let mut px = vec![[0f32; 4]; TILE * TILE];
        let mut held: Option<(u32, Face, Lit<'_>)> = None;
        for i in 0..TILE * TILE {
            if seen[i] == NONE {
                continue;
            }
            if held.as_ref().is_none_or(|h| h.0 != seen[i]) {
                held = self.face(seen[i]).map(|f| (seen[i], self.lit(&f), f)).map(|(i, l, f)| (i, f, l));
            }
            let Some((_, f, l)) = &held else { continue };
            let mid = |v: usize| v as i64 * SNAP as i64 + SNAP as i64 / 2;
            let c = self.color(f, l, mid(at.0 + i % TILE), mid(at.1 + i / TILE));
            px[i] = [c[0], c[1], c[2], 1.0];
        }
        clear.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (_, f) in &clear {
            let l = self.lit(f);
            self.over(f, at, |i, n, x, y| {
                if n > near[i] {
                    let c = self.color(f, &l, x, y);
                    let k = 1.0 - c[3];
                    px[i] = std::array::from_fn(|j| if j < 3 { c[j] * c[3] + px[i][j] * k } else { c[3] + px[i][3] * k });
                }
            });
        }
        let side = TILE / FINE;
        let color = matches!(self.shade, Shade::Textured | Shade::Clay | Shade::Wire);
        Some(
            (0..side * side)
                .map(|i| {
                    let (x, y) = (i % side * FINE, i / side * FINE);
                    let mut s = [0f32; 4];
                    for k in 0..FINE * FINE {
                        let p = px[(y + k / FINE) * TILE + x + k % FINE];
                        (0..4).for_each(|c| s[c] += p[c]);
                    }
                    if s[3] <= 0.0 {
                        return [0; 4];
                    }
                    let one = |v: f32| if color { byte(v / s[3]) } else { (v / s[3] * 255.0).round().clamp(0.0, 255.0) as u8 };
                    [one(s[0]), one(s[1]), one(s[2]), (s[3] / (FINE * FINE) as f32 * 255.0).round().min(255.0) as u8]
                })
                .collect(),
        )
    }
}

/// What a face's colours need that is the same all over it.
struct Lit<'a> {
    m: &'a Material,
    t: &'a Texs<'a>,
    normal: V3,
    /// Where its picture's right and up go (none: no UVs, or a picture squeezed to nothing).
    along: Option<(V3, V3)>,
    /// How many times its pictures are halved to fit, for one of 1 by 1.
    fine: f32,
    /// The corners' distance from the opposite edge, in points.
    high: [f32; 3],
}

impl Scenery<'_> {
    fn lit(&self, f: &Face) -> Lit<'_> {
        let (m, t) = self.material(f.part);
        let p = &self.s.parts[f.part];
        let [a, b, c] = f.ids.map(|i| p.pos[i as usize]);
        let (e1, e2) = (sub(b, a), sub(c, a));
        let mut l = Lit { m, t, normal: unit(cross(e1, e2)), along: None, fine: 0.0, high: [0.0; 3] };
        if !p.uv.is_empty() {
            let [ua, ub, uc] = f.ids.map(|i| p.uv[i as usize]);
            let (d1, d2) = ([ub[0] - ua[0], ub[1] - ua[1]], [uc[0] - ua[0], uc[1] - ua[1]]);
            let det = d1[0] * d2[1] - d2[0] * d1[1];
            let points = f.area as f32 / SNAP / SNAP;
            l.fine = 0.5 * (det.abs().max(1e-20) / points.max(1e-6)).log2();
            if t.normal.is_some() && det.abs() > 1e-20 {
                let k = 1.0 / det;
                // (a picture's up is where V gets less)
                l.along = Some((mul(sub(mul(e1, d2[1]), mul(e2, d1[1])), k), mul(sub(mul(e1, d2[0]), mul(e2, d1[0])), k)));
            }
        }
        if self.shade == Shade::Wire {
            let long = |a: &Corner, b: &Corner| ((a.x - b.x) as f32).hypot((a.y - b.y) as f32).max(1.0);
            let k = f.area as f32 / SNAP;
            l.high = [k / long(&f.c[1], &f.c[2]), k / long(&f.c[2], &f.c[0]), k / long(&f.c[0], &f.c[1])];
        }
        l
    }

    fn color(&self, f: &Face, l: &Lit<'_>, x: i64, y: i64) -> [f32; 4] {
        if self.shade == Shade::Mask {
            return [1.0; 4];
        }
        let p = &self.s.parts[f.part];
        let k = f.shares(x, y);
        if self.shade == Shade::Depth {
            let d = dot(sub(blend(&p.pos, f.ids, k), self.cam.middle), self.cam.back);
            let (near, far) = self.depth;
            let v = if near - far > 1e-12 { 0.1 + 0.9 * (d - far) / (near - far) } else { 1.0 };
            return [v, v, v, 1.0];
        }
        let eye = if self.cam.flat { self.cam.back } else { unit(sub(add(self.cam.middle, mul(self.cam.back, self.cam.far)), blend(&p.pos, f.ids, k))) };
        let mut n = if p.normals.is_empty() { l.normal } else { unit(blend(&p.normals, f.ids, k)) };
        let uv = if p.uv.is_empty() { [0.0; 2] } else { blend(&p.uv, f.ids, k) };
        let tex = |t: Option<&[RgbaImage]>, color: bool| -> Option<[f32; 4]> {
            let t = t.filter(|_| !p.uv.is_empty())?;
            let full = l.fine + 0.5 * (t[0].width() as f32 * t[0].height() as f32).log2();
            Some(sample(&t[(full.max(0.0) as usize).min(t.len() - 1)], uv, color))
        };
        if let (Some((u, v)), Some(t)) = (l.along, tex(l.t.normal, false)) {
            let u = unit(sub(u, mul(n, dot(n, u))));
            let v = unit(sub(v, mul(n, dot(n, v))));
            n = unit(add(add(mul(u, t[0] * 2.0 - 1.0), mul(v, t[1] * 2.0 - 1.0)), mul(n, (t[2] * 2.0 - 1.0).max(0.05))));
        }
        // (a face seen from behind is lit as from its front)
        if dot(l.normal, eye) * dot(l.normal, n).signum() < 0.0 {
            n = mul(n, -1.0);
        }
        if self.shade == Shade::Normal {
            let v = [dot(n, self.cam.right), dot(n, self.cam.up), dot(n, self.cam.back).max(0.0)];
            return [v[0] * 0.5 + 0.5, v[1] * 0.5 + 0.5, v[2] * 0.5 + 0.5, 1.0];
        }
        let (mut base, mut metal, mut rough) = ([0.42, 0.42, 0.43, 1.0], 0.0, 0.75);
        let mut glow = [0.0; 3];
        if self.shade == Shade::Textured {
            base = l.m.base;
            if let Some(t) = tex(l.t.base, true) {
                (0..4).for_each(|c| base[c] *= t[c]);
            }
            if !p.colors.is_empty() {
                let v = blend(&p.colors, f.ids, k);
                (0..4).for_each(|c| base[c] *= v[c]);
            }
            (metal, rough) = (l.m.metallic, l.m.roughness);
            if let Some(t) = tex(l.t.metal, false) {
                (metal, rough) = (metal * t[2], rough * t[1]);
            }
            if l.m.glow != [0.0; 3] {
                let t = if l.t.glow.is_some() { tex(l.t.glow, true).unwrap_or([0.0; 4]) } else { [1.0; 4] };
                glow = std::array::from_fn(|c| l.m.glow[c] * t[c]);
            }
        }
        let rough = rough.clamp(0.08, 1.0);
        // (light goes with the camera: a large one from the upper left, a weak one from the right, a sky over it all)
        let cam = &self.cam;
        let key = unit(add(add(mul(cam.right, -0.45), mul(cam.up, 0.75)), mul(cam.back, 0.7)));
        let side = unit(add(add(mul(cam.right, 0.9), mul(cam.up, 0.1)), mul(cam.back, 0.45)));
        let sky = 0.38 + 0.2 * n[1];
        let lit = sky + 0.85 * dot(n, key).max(0.0) + 0.22 * dot(n, side).max(0.0);
        let face = dot(n, eye).clamp(0.0, 1.0);
        let rim = (1.0 - face).powi(5) * (1.0 - rough);
        let back = sub(mul(n, 2.0 * dot(n, eye)), eye);
        // (what it mirrors: a floor, a wall, a bright ceiling, and the large light as a soft box)
        let soft = |v: f32| v.clamp(0.0, 1.0);
        let wide = 0.08 + rough * 0.6;
        let room = 0.22 + 0.55 * soft(back[1] / (wide + 0.4) + 0.35) + 0.9 * soft((dot(back, key) - 0.86 + wide * 0.5) / wide) * (1.0 - rough * 0.75);
        let gloss = {
            let h = unit(add(key, eye));
            let e = 2.0 / (rough * rough * rough * rough) - 2.0;
            soft(dot(n, h)).powf(e.clamp(1.0, 2000.0)) * (e.min(2000.0) + 8.0) / 40.0 * dot(n, key).max(0.0)
        };
        let mut out = [0.0; 4];
        for c in 0..3 {
            let f0 = 0.04 + (base[c] - 0.04) * metal;
            let shine = f0 + (1.0 - f0) * rim;
            out[c] = base[c] * (1.0 - metal) * lit * 0.92 + shine * (room * (1.0 - rough * 0.35) * (metal + (1.0 - metal) * (1.0 - rough)) + gloss.min(6.0) * 0.8) + glow[c];
        }
        // (bright things roll off rather than clip)
        for v in &mut out[..3] {
            if *v > 0.8 {
                *v = 0.8 + 0.2 * (1.0 - (-(*v - 0.8) / 0.2).exp());
            }
        }
        out[3] = base[3].clamp(0.0, 1.0);
        if self.shade == Shade::Wire {
            let e = f.edges(x, y);
            let near = (0..3).map(|i| e[i] as f32 / f.area as f32 * l.high[i]).fold(f32::INFINITY, f32::min);
            let k = (1.6 - near).clamp(0.0, 1.0) * 0.85;
            for (c, ink) in [0.02, 0.05, 0.09].into_iter().enumerate() {
                out[c] = out[c] * (1.0 - k) + ink * k;
            }
        }
        out
    }
}

/// A picture over a colour.
pub fn over(img: &RgbaImage, on: [u8; 3]) -> RgbaImage {
    let mut out = img.clone();
    for p in out.pixels_mut() {
        let a = u32::from(p[3]);
        (0..3).for_each(|c| p[c] = ((u32::from(p[c]) * a + u32::from(on[c]) * (255 - a) + 127) / 255) as u8);
        p[3] = 255;
    }
    out
}
