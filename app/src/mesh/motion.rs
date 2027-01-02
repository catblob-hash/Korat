//! Motions of a skeleton: where every joint is in each moment, whatever file says it (BVH here, the others in `pose` and
//! `rig`), and a picture of one moment: its bones as sticks, or as lines where it is of a picture and has no depth.

use std::path::Path;

use image::RgbaImage;

use super::math::*;
use super::raster::{self, Shade, View};
use super::{Material, Part, Scene, pose, shapes};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Joint {
    pub name: String,
    /// The end of a limb: no joint of its own.
    pub end: bool,
    /// Which side of the body it is on: 0 neither, 1 left, 2 right.
    pub side: u8,
    /// One of many close together: a finger's, a face's.
    pub small: bool,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Motion {
    pub joints: Vec<Joint>,
    /// Which joints a bone goes between.
    pub bones: Vec<[usize; 2]>,
    /// Where each joint is, moment by moment (not a number: not seen in it).
    pub frames: Vec<Vec<V3>>,
    /// Seconds a frame.
    pub step: f64,
    /// Of a picture: across and down in it, no depth.
    pub flat: bool,
    /// Whether it stands on something.
    pub floor: bool,
    pub people: usize,
}

pub fn load(path: &Path) -> Result<Motion, String> {
    let b = std::fs::read(path).map_err(|e| format!("读不了 {}：{e}", path.display()))?;
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or_default().to_ascii_lowercase();
    pose::read(&b, &ext).and_then(Motion::checked).map_err(|e| format!("{}：{e}", path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()))
}

/// BVH: joints hanging from each other, and their numbers frame by frame.
pub fn parse(text: &str) -> Result<Motion, String> {
    const BAD: &str = "BVH 读不懂";
    #[derive(Default)]
    struct Own {
        up: Option<usize>,
        offset: V3,
        /// Its numbers in a frame, in order: a move along an axis (0–2) or a turn about one (3–5).
        ways: Vec<u8>,
    }
    let mut m = Motion { step: RATE, floor: true, ..Motion::default() };
    let mut own: Vec<Own> = Vec::new();
    let mut lines = text.lines();
    let (mut at, mut new) = (Vec::<usize>::new(), false);
    let mut braces = 0;
    for l in lines.by_ref() {
        let w: Vec<&str> = l.split_ascii_whitespace().collect();
        match w.first().map(|s| s.to_ascii_uppercase()).as_deref() {
            Some("ROOT" | "JOINT" | "END") => {
                let end = w[0].eq_ignore_ascii_case("end");
                m.joints.push(if end { Joint { end, ..Joint::default() } } else { Joint::named(&w[1..].join(" ")) });
                own.push(Own { up: at.last().copied(), ..Own::default() });
                new = true;
            }
            Some("{") => {
                if std::mem::take(&mut new) {
                    at.push(own.len() - 1);
                }
                braces += 1;
            }
            Some("}") => {
                at.pop();
                braces -= 1;
            }
            Some("OFFSET") => {
                let v: Vec<f32> = w[1..].iter().filter_map(|x| x.parse().ok()).collect();
                let k = *at.last().ok_or(BAD)?;
                own[k].offset = v.try_into().map_err(|_| BAD)?;
            }
            Some("CHANNELS") => {
                let k = *at.last().ok_or(BAD)?;
                for c in w.iter().skip(2) {
                    let c = c.to_ascii_lowercase();
                    let axis = match c.bytes().next() {
                        Some(b'x') => 0,
                        Some(b'y') => 1,
                        Some(b'z') => 2,
                        _ => return Err(BAD.into()),
                    };
                    own[k].ways.push(axis + if c.ends_with("rotation") { 3 } else { 0 });
                }
            }
            Some("MOTION") => break,
            _ => {}
        }
    }
    if own.is_empty() || braces != 0 {
        return Err(BAD.into());
    }
    m.bones = own.iter().enumerate().filter_map(|(i, j)| Some([j.up?, i])).collect();
    m.sided(&m.bones.clone());
    let many: usize = own.iter().map(|j| j.ways.len()).sum();
    for l in lines {
        let l = l.trim();
        if let Some(v) = l.strip_prefix("Frame Time:") {
            m.step = v.trim().parse().ok().filter(|v| *v > 0.0).unwrap_or(m.step);
        } else if !l.is_empty() && !l.starts_with("Frames") {
            let v: Vec<f32> = l.split_ascii_whitespace().filter_map(|x| x.parse().ok()).collect();
            if v.len() < many {
                return Err("BVH 的帧不完整".into());
            }
            let mut v = v.into_iter();
            let mut at: Vec<M4> = Vec::with_capacity(own.len());
            for j in &own {
                let (mut off, mut turn) = (j.offset, ONE);
                for w in &j.ways {
                    let x = v.next().unwrap_or(0.0);
                    if *w < 3 {
                        // (a place, not a step from its own: what the format means for the root, and holds for others too)
                        off[*w as usize] = x + if j.up.is_some() { 0.0 } else { j.offset[*w as usize] };
                    } else {
                        turn = times(&turn, &about(*w as usize - 3, x));
                    }
                }
                let own = times(&moved(off), &turn);
                at.push(j.up.map_or(own, |u| times(&at[u], &own)));
            }
            m.frames.push(at.iter().map(|m| [m[3][0], m[3][1], m[3][2]]).collect());
        }
    }
    if m.frames.is_empty() { Err("BVH 里没有帧".into()) } else { Ok(m) }
}

/// Seconds a frame where nobody says it.
pub const RATE: f64 = 1.0 / 30.0;

impl Joint {
    /// The side by its name: "LeftArm", "lShldr", "Arm_L", "mixamorig:LeftHand".
    pub fn named(name: &str) -> Joint {
        let n = name.rsplit([':', '|']).next().unwrap_or_default();
        let low = n.to_ascii_lowercase();
        let short = |c: char| n.starts_with(c) && n[1..].starts_with(|c: char| c.is_ascii_uppercase()) || low.ends_with(&format!("_{c}")) || low.ends_with(&format!(".{c}")) || low.starts_with(&format!("{c}_"));
        let side = if low.contains("left") || low.contains('左') || short('l') {
            1
        } else if low.contains("right") || low.contains('右') || short('r') {
            2
        } else {
            0
        };
        Joint { name: name.to_owned(), side, ..Joint::default() }
    }
}

impl Motion {
    /// What hangs on a side is of it (`ups`: a joint and what hangs from it, the upper ones first).
    pub fn sided(&mut self, ups: &[[usize; 2]]) {
        for [up, j] in ups {
            if self.joints[*j].side == 0 {
                self.joints[*j].side = self.joints[*up].side;
            }
        }
    }

    /// Every frame as long as there are joints, none of it farther than a picture can show.
    pub(super) fn checked(mut self) -> Result<Motion, String> {
        let n = self.joints.len();
        self.bones.retain(|b| b[0] < n && b[1] < n);
        for f in &mut self.frames {
            f.resize(n, [f32::NAN; 3]);
            f.iter_mut().filter(|p| p.iter().any(|v| !v.is_finite() || v.abs() > 1e12)).for_each(|p| *p = [f32::NAN; 3]);
        }
        if !self.step.is_finite() || self.step <= 0.0 {
            self.step = RATE;
        }
        if n == 0 || !self.frames.iter().flatten().any(|p| p[0].is_finite()) {
            return Err("里面没有姿势".into());
        }
        Ok(self)
    }

    /// How long it goes on (0: it is one pose).
    pub fn length(&self) -> f64 {
        if self.frames.len() < 2 { 0.0 } else { self.frames.len() as f64 * self.step }
    }

    /// Where every joint is in a frame.
    pub fn pose(&self, frame: usize) -> &[V3] {
        &self.frames[frame.min(self.frames.len() - 1)]
    }

    /// Its frames, sixty of them at most.
    fn some(&self) -> impl Iterator<Item = &Vec<V3>> {
        self.frames.iter().step_by((self.frames.len() / 60).max(1))
    }

    /// How far it reaches from its root's place on the floor, over all of it, and the floor's height.
    fn room(&self) -> (f32, f32, f32) {
        let (mut wide, mut lo, mut hi) = (0f32, f32::INFINITY, f32::NEG_INFINITY);
        for p in self.some() {
            let o = root(p);
            for q in p.iter().filter(|q| q[0].is_finite()) {
                wide = wide.max((q[0] - o[0]).hypot(q[2] - o[2]));
                (lo, hi) = (lo.min(q[1]), hi.max(q[1]));
            }
        }
        if lo > hi { (1e-6, 0.0, 1e-6) } else { (wide.max(1e-6), lo, hi) }
    }
}

/// What the camera goes along with: the first joint that is there.
fn root(p: &[V3]) -> V3 {
    p.iter().find(|q| q[0].is_finite()).copied().unwrap_or([0.0; 3])
}

/// A pose of a picture as lines, over nothing: as large as all of its frames together need.
fn flat(m: &Motion, frame: usize, w: u32, h: u32, solid: bool) -> RgbaImage {
    use std::fmt::Write;
    let all = Bounds::of(m.some().flatten().filter(|p| p[0].is_finite()));
    let size = all.size();
    let reach = size[0].max(size[1]).max(1e-6);
    let (wide, tall) = (size[0].max(reach * 0.05) + reach * 0.08, size[1].max(reach * 0.05) + reach * 0.08);
    // (a unit of the drawing's: a thousandth of its longer side)
    let k = 1000.0 / reach;
    let at = |p: V3| ((p[0] - all.middle()[0] + wide / 2.0) * k, (p[1] - all.middle()[1] + tall / 2.0) * k);
    let color = |side: u8| if solid { "#fff" } else { ["#9a9ba3", "#4a90e8", "#f0702e"][usize::from(side.min(2))] };
    let mut s = format!("<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{0}\" height=\"{1}\"><g stroke-linecap=\"round\">", wide * k, tall * k);
    let p = m.pose(frame);
    for [a, b] in m.bones.iter().filter(|b| b.iter().all(|i| p[*i][0].is_finite())) {
        let (j, (x0, y0), (x1, y1)) = (&m.joints[*b], at(p[*a]), at(p[*b]));
        let side = if m.joints[*a].side == j.side { j.side } else { m.joints[*a].side.max(j.side) };
        let side = if m.joints[*a].side != 0 && j.side != 0 && m.joints[*a].side != j.side { 0 } else { side };
        let _ = write!(s, "<path d=\"M{x0:.1} {y0:.1}L{x1:.1} {y1:.1}\" stroke=\"{}\" stroke-width=\"{}\"/>", color(side), if j.small { 5 } else { 12 });
    }
    for (j, p) in m.joints.iter().zip(p).filter(|(_, p)| p[0].is_finite()) {
        let (x, y) = at(*p);
        let _ = write!(s, "<circle cx=\"{x:.1}\" cy=\"{y:.1}\" r=\"{}\" fill=\"{}\"/>", if j.small { 4 } else { 11 }, color(j.side));
    }
    s += "</g></svg>";
    fluent::svg_image(&s, w, h).and_then(|(px, w, h)| RgbaImage::from_raw(w, h, px)).unwrap_or_else(|| RgbaImage::new(1, 1))
}

/// A picture of a moment (seconds) over nothing; the camera goes along with it, a floor below shows that it moves.
pub fn render(m: &Motion, t: f64, v: &View, w: u32, h: u32) -> RgbaImage {
    pictures(m, v, w, h)(t)
}

/// [`render`] for many moments: what they have in common is worked out once.
pub fn pictures<'a>(m: &'a Motion, v: &'a View, w: u32, h: u32) -> Box<dyn Fn(f64) -> RgbaImage + Sync + 'a> {
    let frame = move |t: f64| ((t / m.step).round().max(0.0) as usize).min(m.frames.len() - 1);
    if m.flat {
        return Box::new(move |t| {
            // (in the middle of what was asked for)
            let img = flat(m, frame(t), w, h, v.shade == Shade::Mask);
            let mut out = RgbaImage::new(w, h);
            image::imageops::replace(&mut out, &img, i64::from(w.saturating_sub(img.width()) / 2), i64::from(h.saturating_sub(img.height()) / 2));
            out
        });
    }
    let (wide, lo, hi) = m.room();
    let tall = (hi - lo).max(wide);
    let thick = tall * 0.022;
    let rod = shapes::shape(2, [1.0; 3], 10);
    let ball = shapes::shape(1, [1.0; 3], 12);
    Box::new(move |t| {
        let p = m.pose(frame(t));
        let root = root(p);
        let ink = |c: [f32; 3]| Material { base: [c[0], c[1], c[2], 1.0], ..Material::default() };
        let mut s = Scene { materials: vec![ink([0.55, 0.55, 0.58]), ink([0.12, 0.38, 0.85]), ink([0.9, 0.33, 0.1]), ink([0.30, 0.31, 0.33])], ..Scene::default() };
        let mut put = |shape: &Scene, at: M4, material: usize| {
            let mut q: Part = shape.parts[0].clone();
            super::ops::place(&mut q, &at);
            q.material = Some(material);
            s.parts.push(q);
        };
        let seen = |i: usize| p[i][0].is_finite();
        for (i, j) in m.joints.iter().enumerate().filter(|(i, _)| seen(*i)) {
            let r = if j.small { thick * 0.45 } else { thick };
            put(&ball, times(&moved(sub(p[i], [0.0, r * 0.7, 0.0])), &scaled([r * 1.4; 3])), usize::from(j.side));
        }
        for [u, i] in m.bones.iter().copied().filter(|b| b.iter().all(|i| seen(*i))) {
            let (a, d) = (p[u], sub(p[i], p[u]));
            let l = len(d);
            let thick = if m.joints[i].small { thick * 0.45 } else { thick };
            // (one longer than all of it is tall: from a root far off to its hips, no bone)
            if l < thick * 0.5 || l > tall * 1.01 {
                continue;
            }
            let y = mul(d, 1.0 / l);
            let x = unit(if y[1].abs() < 0.9 { cross([0.0, 1.0, 0.0], y) } else { cross([1.0, 0.0, 0.0], y) });
            let z = cross(x, y);
            let col = |v: V3, k: f32, w: f32| [v[0] * k, v[1] * k, v[2] * k, w];
            put(&rod, [col(x, thick, 0.0), col(y, l, 0.0), col(z, thick, 0.0), [a[0], a[1], a[2], 1.0]], usize::from(m.joints[i].side));
        }
        // (the floor: lines a fifth of its height apart, standing still while it walks)
        let step = tall * 0.25;
        let reach = (wide * 1.25).max(tall * 0.6);
        let line = tall * 0.003;
        let mut floor = Part { material: Some(3), ..Part::default() };
        for axis in [0, 2] {
            let (o, along) = (root[axis], 2 - axis);
            for k in ((o - reach) / step).ceil() as i32..=((o + reach) / step).floor() as i32 {
                let c = k as f32 * step;
                let half = (reach * reach - (c - o) * (c - o)).max(0.0).sqrt();
                let from = floor.pos.len() as u32;
                for (a, b) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                    let mut q = [0.0, lo - thick * 0.7, 0.0];
                    q[axis] = c + a * line;
                    q[along] = root[along] + b * half;
                    floor.pos.push(q);
                }
                floor.tris.extend([[from, from + 1, from + 2], [from, from + 2, from + 3]]);
            }
        }
        if m.floor && !matches!(v.shade, Shade::Mask) {
            s.parts.push(floor);
        }
        raster::render_in(&s, v, &raster::Ball { middle: [root[0], (lo + hi) / 2.0, root[2]], reach: ((hi - lo) / 2.0).hypot(wide * 0.6) * 1.05 }, w, h)
    })
}
