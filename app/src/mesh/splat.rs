//! Gaussian splats: a cloud of soft ellipsoids. PLY as trainers write it, and SuperSplat's packed one; .splat; .ksplat; .spz
//! (1–4); SOG (1–3). Kept Y up like a scene: the files that are Y down (all but .spz) are turned on reading and writing.

use std::path::Path;

use image::{Rgba, RgbaImage};

use super::math::*;
use super::raster::{Ball, Camera, Shade, View, each};
use super::{ply, zip};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Splats {
    pub pos: Vec<V3>,
    /// How far each reaches along its own axes (one sigma).
    pub size: Vec<V3>,
    pub turn: Vec<Quat>,
    /// As a screen has it, and how solid: 0–1.
    pub color: Vec<[f32; 4]>,
    /// How its colour changes with the side it is seen from: `bands` coefficients each of red, green and blue a splat (0,
    /// 3, 8 or 15; kept for writing, not drawn).
    pub rest: Vec<f32>,
    pub bands: usize,
}

const DC: f32 = 0.282_094_8;
/// The coefficients that change sign when it is turned half round X.
const FLIP: [f32; 15] = [-1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0];

/// Endings of splat files that are read, and written.
pub const FORMATS: [&str; 3] = ["ply", "splat", "spz"];

fn soft(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}
fn hard(v: f32) -> f32 {
    let v = v.clamp(1e-5, 1.0 - 1e-5);
    (v / (1.0 - v)).ln()
}

impl Splats {
    pub fn len(&self) -> usize {
        self.pos.len()
    }
    pub fn is_empty(&self) -> bool {
        self.pos.is_empty()
    }
    /// Half round X: from Y down to Y up, and back.
    fn over(mut self) -> Splats {
        self.pos.iter_mut().for_each(|p| *p = [p[0], -p[1], -p[2]]);
        self.turn.iter_mut().for_each(|q| *q = [q[0], -q[1], -q[2], q[3]]);
        if self.bands > 0 {
            self.rest.chunks_exact_mut(self.bands * 3).for_each(|r| r.iter_mut().enumerate().for_each(|(i, v)| *v *= FLIP[i / 3]));
        }
        self
    }
    /// Turned a quarter about X so that what was up along Z is up along Y (its seen-from-the-side colours are dropped).
    pub fn upright(mut self) -> Splats {
        let h = std::f32::consts::FRAC_1_SQRT_2;
        self.pos.iter_mut().for_each(|p| *p = [p[0], p[2], -p[1]]);
        self.turn.iter_mut().for_each(|q| *q = [h * (q[0] - q[3]), h * (q[1] + q[2]), h * (q[2] - q[1]), h * (q[3] + q[0])]);
        (self.rest, self.bands) = (Vec::new(), 0);
        self
    }
    /// Upside down made upright.
    pub fn flipped(self) -> Splats {
        self.over()
    }
    fn checked(self) -> Result<Splats, String> {
        if self.is_empty() {
            return Err("里面没有高斯点".into());
        }
        Ok(self)
    }
    /// What a camera is set for to see most of it.
    pub fn ball(&self) -> Ball {
        let b = self.bounds();
        let within = |p: &&V3| (0..3).all(|i| p[i] >= b.lo[i] && p[i] <= b.hi[i]);
        Ball::of(&b, self.pos.iter().filter(within))
    }
    /// The box most of it is in: the few far off do not count.
    pub fn bounds(&self) -> Bounds {
        let step = (self.len() / 200_000).max(1);
        let mut b = Bounds { lo: [0.0; 3], hi: [0.0; 3] };
        for i in 0..3 {
            let mut v: Vec<f32> = (0..self.len()).step_by(step).filter(|k| self.color[*k][3] > 0.05).map(|k| self.pos[k][i]).collect();
            if v.is_empty() {
                v = self.pos.iter().map(|p| p[i]).collect();
            }
            v.sort_by(f32::total_cmp);
            let off = v.len() / 200;
            (b.lo[i], b.hi[i]) = (v[off], v[v.len() - 1 - off]);
        }
        b
    }
}

pub fn load(path: &Path) -> Result<Splats, String> {
    let b = std::fs::read(path).map_err(|e| format!("读不了 {}：{e}", path.display()))?;
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or_default().to_ascii_lowercase();
    from_bytes(&b, &ext).map_err(|e| format!("{}：{e}", path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()))
}

pub fn from_bytes(b: &[u8], ext: &str) -> Result<Splats, String> {
    match ext {
        _ if b.starts_with(b"ply") => read_ply(b),
        _ if b.starts_with(&[0x1F, 0x8B]) => read_spz(&zip::gunzip(b)?),
        _ if b.starts_with(b"NGSP") => read_spz(b),
        _ if b.starts_with(b"PK") => read_sog(b),
        "splat" => read_splat(b),
        "ksplat" => read_ksplat(b).ok_or_else(|| "KSPLAT 坏了".into()),
        _ => Err("不认识这种高斯泼溅文件：要 PLY、SPLAT、KSPLAT、SPZ 或 SOG".into()),
    }?
    .checked()
}

pub fn save(s: &Splats, path: &Path) -> Result<(), String> {
    let b = match path.extension().and_then(|e| e.to_str()).unwrap_or_default() {
        "ply" => write_ply(s),
        "splat" => write_splat(s),
        "spz" => write_spz(s),
        x => return Err(format!("写不了 {x}：要 {}", FORMATS.join("、"))),
    };
    std::fs::write(path, b).map_err(|e| format!("写不了 {}：{e}", path.display()))
}

// ---------------------------------------------------------------- PLY

fn read_ply(b: &[u8]) -> Result<Splats, String> {
    let all = ply::elements(b)?;
    let v = all.iter().find(|e| e.name == "vertex").ok_or("PLY 里没有高斯点")?;
    if let Some(c) = all.iter().find(|e| e.name == "chunk") {
        return read_packed(c, v, all.iter().find(|e| e.name == "sh"));
    }
    const LACK: &str = "这个 PLY 不是高斯泼溅";
    let col = |n: &str| v.col(n).ok_or(LACK);
    let three = |n: [&str; 3]| -> Result<[&[f32]; 3], &str> { Ok([col(n[0])?, col(n[1])?, col(n[2])?]) };
    let (p, c, s) = (three(["x", "y", "z"])?, three(["f_dc_0", "f_dc_1", "f_dc_2"])?, three(["scale_0", "scale_1", "scale_2"])?);
    let (o, r) = (col("opacity")?, [col("rot_0")?, col("rot_1")?, col("rot_2")?, col("rot_3")?]);
    let rest: Vec<&[f32]> = (0..45).map_while(|i| v.col(&format!("f_rest_{i}"))).collect();
    let bands = [15, 8, 3].into_iter().find(|n| rest.len() >= n * 3).unwrap_or(0);
    let had = rest.len() / 3;
    let n = v.count;
    Ok(Splats {
        pos: (0..n).map(|i| p.map(|p| p[i])).collect(),
        size: (0..n).map(|i| s.map(|s| s[i].exp())).collect(),
        turn: (0..n).map(|i| [r[1][i], r[2][i], r[3][i], r[0][i]]).collect(),
        color: (0..n).map(|i| [0.5 + DC * c[0][i], 0.5 + DC * c[1][i], 0.5 + DC * c[2][i], soft(o[i])]).collect(),
        rest: (0..n).flat_map(|i| (0..bands).flat_map(move |k| (0..3).map(move |c| (i, c * had + k)))).map(|(i, k)| rest[k][i]).collect(),
        bands,
    }
    .over())
}

/// SuperSplat's packed PLY: numbers of 32 bits within a box for every 256.
fn read_packed(c: &ply::Element, v: &ply::Element, _sh: Option<&ply::Element>) -> Result<Splats, String> {
    const LACK: &str = "这个 PLY 不是高斯泼溅";
    let col = |n: &str| v.col(n).ok_or(LACK);
    let (p, r, s, k) = (col("packed_position")?, col("packed_rotation")?, col("packed_scale")?, col("packed_color")?);
    if c.count * 256 < v.count {
        return Err("PLY 不完整".into());
    }
    let within = |what: &str, xyz: [&str; 3], i: usize, t: V3| -> V3 {
        std::array::from_fn(|a| {
            let get = |m: &str| c.col(&format!("{m}_{}{}", what, xyz[a])).map(|v| v[i]);
            let (lo, hi) = (get("min").unwrap_or(0.0), get("max").unwrap_or(1.0));
            lo + (hi - lo) * t[a]
        })
    };
    let near = |b: u32| -> V3 { [(b >> 21) as f32 / 2047.0, (b >> 11 & 1023) as f32 / 1023.0, (b & 2047) as f32 / 2047.0] };
    let mut out = Splats::default();
    for i in 0..v.count {
        let at = i / 256;
        out.pos.push(within("", ["x", "y", "z"], at, near(p[i].to_bits())));
        out.size.push(within("scale_", ["x", "y", "z"], at, near(s[i].to_bits())).map(|v| v.clamp(-20.0, 20.0).exp()));
        let b = r[i].to_bits();
        let abc = [20, 10, 0].map(|s| ((b >> s & 1023) as f32 / 1023.0 - 0.5) * std::f32::consts::SQRT_2);
        out.turn.push(smallest(abc, (b >> 30) as usize));
        let b = k[i].to_bits();
        let v = [24, 16, 8, 0].map(|s| (b >> s & 255) as f32 / 255.0);
        let rgb = within("", ["r", "g", "b"], at, [v[0], v[1], v[2]]);
        out.color.push([rgb[0], rgb[1], rgb[2], v[3]]);
    }
    Ok(out.over())
}

/// A turn from three of its four numbers (w, x, y, z without the largest).
fn smallest(abc: V3, gone: usize) -> Quat {
    let d = (1.0 - dot(abc, abc)).max(0.0).sqrt();
    let mut q = [0.0; 4];
    let mut k = abc.into_iter();
    for (i, v) in q.iter_mut().enumerate() {
        *v = if i == gone { d } else { k.next().unwrap_or(0.0) };
    }
    [q[1], q[2], q[3], q[0]]
}

fn write_ply(s: &Splats) -> Vec<u8> {
    let s = s.clone().over();
    let mut h = format!("ply\nformat binary_little_endian 1.0\nelement vertex {}\n", s.len());
    for n in ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"] {
        h += &format!("property float {n}\n");
    }
    (0..s.bands * 3).for_each(|i| h += &format!("property float f_rest_{i}\n"));
    for n in ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"] {
        h += &format!("property float {n}\n");
    }
    let mut out = (h + "end_header\n").into_bytes();
    out.reserve(s.len() * (17 + s.bands * 3) * 4);
    for i in 0..s.len() {
        let mut put = |v: f32| out.extend(v.to_le_bytes());
        s.pos[i].into_iter().chain([0.0; 3]).for_each(&mut put);
        s.color[i][..3].iter().for_each(|c| put((c - 0.5) / DC));
        for c in 0..3 {
            (0..s.bands).for_each(|k| put(s.rest[(i * s.bands + k) * 3 + c]));
        }
        put(hard(s.color[i][3]));
        s.size[i].iter().for_each(|v| put(v.max(1e-12).ln()));
        let q = s.turn[i];
        [q[3], q[0], q[1], q[2]].into_iter().for_each(&mut put);
    }
    out
}

// ---------------------------------------------------------------- .splat

fn f(b: &[u8], at: usize) -> f32 {
    f32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}
fn to_byte(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn read_splat(b: &[u8]) -> Result<Splats, String> {
    if b.len() % 32 != 0 {
        return Err("SPLAT 不完整".into());
    }
    let mut s = Splats::default();
    for r in b.chunks_exact(32) {
        s.pos.push([f(r, 0), f(r, 4), f(r, 8)]);
        s.size.push([f(r, 12), f(r, 16), f(r, 20)]);
        s.color.push([r[24], r[25], r[26], r[27]].map(|v| f32::from(v) / 255.0));
        let q = [r[28], r[29], r[30], r[31]].map(|v| (f32::from(v) - 128.0) / 128.0);
        s.turn.push([q[1], q[2], q[3], q[0]]);
    }
    Ok(s.over())
}

fn write_splat(s: &Splats) -> Vec<u8> {
    let s = s.clone().over();
    // (viewers show them as they come: the ones that matter most first)
    let mut order: Vec<usize> = (0..s.len()).collect();
    let weight = |i: &usize| s.size[*i].iter().product::<f32>() * s.color[*i][3];
    order.sort_by(|a, b| weight(b).total_cmp(&weight(a)));
    let mut out = Vec::with_capacity(s.len() * 32);
    for i in order {
        s.pos[i].iter().chain(&s.size[i]).for_each(|v| out.extend(v.to_le_bytes()));
        out.extend(s.color[i].map(to_byte));
        let [x, y, z, w] = one(s.turn[i]);
        out.extend([w, x, y, z].map(|v| (v * 128.0 + 128.0).round().clamp(0.0, 255.0) as u8));
    }
    out
}

fn one(q: Quat) -> Quat {
    let l = q.iter().map(|v| v * v).sum::<f32>().sqrt();
    if l > 1e-12 { q.map(|v| v / l) } else { [0.0, 0.0, 0.0, 1.0] }
}

// ---------------------------------------------------------------- .ksplat

/// GaussianSplats3D's: sections of splats, places in one of the smaller kinds told within the bucket each is in.
fn read_ksplat(b: &[u8]) -> Option<Splats> {
    let n32 = |at: usize| b.get(at..at + 4).map(|v| u32::from_le_bytes([v[0], v[1], v[2], v[3]]) as usize);
    let n16 = |at: usize| b.get(at..at + 2).map(|v| u16::from_le_bytes([v[0], v[1]]));
    let (sections, level) = (n32(4)?, n16(20)?);
    if b[0] != 0 || level > 2 || sections > 1024 {
        return None;
    }
    // (places, sizes, turns, colour; then what it is seen from the side as)
    let (small, unit) = if level == 0 { (false, 4) } else { (true, 2) };
    let mut base = 4096 + sections * 1024;
    let mut s = Splats::default();
    for k in 0..sections {
        let h = 4096 + k * 1024;
        let (count, room, size, buckets) = (n32(h)?, n32(h + 4)?, n32(h + 8)?, n32(h + 12)?);
        let (block, bucket) = (f(b.get(h + 16..h + 20)?, 0), n16(h + 20)? as usize);
        let range = match n32(h + 24)? {
            0 => 32767.0,
            v => v as f32,
        };
        let (full, partly) = (n32(h + 32)?, n32(h + 36)?);
        let shape = *[0usize, 9, 24, 45].get(n16(h + 40)? as usize)? * [4, 2, 1][level as usize];
        let each = 10 * unit + 4 + shape;
        let centres = base.checked_add(partly.checked_mul(4)?)?;
        let from = centres.checked_add(bucket.checked_mul(buckets)?)?;
        let next = from.checked_add(each.checked_mul(room)?)?;
        if count > room || from.checked_add(each.checked_mul(count)?)? > b.len() {
            return None;
        }
        // (full buckets first; how many each of the others has is told)
        let (mut at, mut left) = (0, if full > 0 { size } else { n32(base).unwrap_or(0) });
        for i in 0..count {
            while small && left == 0 {
                at += 1;
                left = if at < full { size } else { n32(base + at.checked_sub(full).filter(|p| *p < partly)? * 4)? };
            }
            left = left.wrapping_sub(1);
            let p = b.get(from + i * each..from + i * each + each)?;
            let short = |at: usize| u16::from_le_bytes([p[at], p[at + 1]]);
            if small {
                let c = b.get(centres + at * bucket..centres + at * bucket + 12)?;
                s.pos.push(std::array::from_fn(|a| (f32::from(short(a * 2)) - range) * (block / 2.0 / range) + f(c, a * 4)));
            } else {
                s.pos.push([0, 4, 8].map(|a| f(p, a)));
            }
            let number = |i: usize| if small { super::pose::half(short(i * 2)) } else { f(p, i * 4) };
            s.size.push([3, 4, 5].map(number));
            s.turn.push([7, 8, 9, 6].map(number));
            s.color.push([0, 1, 2, 3].map(|c| f32::from(p[10 * unit + c]) / 255.0));
        }
        base = next;
    }
    Some(s.over())
}

// ---------------------------------------------------------------- .spz

fn read_spz(b: &[u8]) -> Result<Splats, String> {
    const SHORT: &str = "SPZ 不完整";
    if b.get(..4) != Some(b"NGSP") {
        return Err("SPZ 读不懂".into());
    }
    let n32 = |at: usize| b.get(at..at + 4).map(|v| u32::from_le_bytes([v[0], v[1], v[2], v[3]])).ok_or(SHORT);
    let (version, n) = (n32(4)?, n32(8)? as usize);
    if !(1..=4).contains(&version) {
        return Err(format!("读不了第 {version} 版的 SPZ"));
    }
    let head = b.get(12..16).ok_or(SHORT)?;
    let told = *[0, 3, 8, 15, 24].get(head[0] as usize).ok_or("SPZ 读不懂")?;
    let unit = 1.0 / (1u32 << head[1].min(31)) as f32;
    // (places, how solid, colours, sizes, turns, what changes with the side it is seen from: one after the other, or from
    // the fourth version on each packed by itself)
    let wide = [if version == 1 { 6 } else { 9 }, 1, 3, 3, if version >= 3 { 4 } else { 3 }, told * 3];
    let mut runs: Vec<std::borrow::Cow<[u8]>> = Vec::new();
    let mut at = if version == 4 { n32(16)? as usize } else { 16 };
    for (k, w) in wide.iter().enumerate() {
        let size = n.checked_mul(*w).ok_or(SHORT)?;
        let run = if version < 4 {
            let v = b.get(at..at.checked_add(size).ok_or(SHORT)?).ok_or(SHORT)?;
            at += size;
            v.into()
        } else if size == 0 {
            Vec::new().into()
        } else {
            // (a table of how long each is packed, then they)
            let long = |i: usize| b.get(at + i * 16..at + i * 16 + 8).map(|v| u64::from_le_bytes([v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]]) as usize).ok_or(SHORT);
            let mut from = at + usize::from(head[3]) * 16;
            for i in 0..k {
                from = from.checked_add(long(i)?).ok_or(SHORT)?;
            }
            zip::unzstd(b.get(from..from.checked_add(long(k)?).ok_or(SHORT)?).ok_or(SHORT)?, size)?.into()
        };
        runs.push(run);
    }
    let [p, a, c, s, r, h] = std::array::from_fn(|i| runs[i].as_ref());
    let bands = told.min(15);
    let place = |i: usize| -> f32 {
        if version == 1 {
            let v = u16::from_le_bytes([p[i * 2], p[i * 2 + 1]]);
            let (e, m) = (i32::from(v >> 10 & 31), f32::from(v & 1023));
            let x = if e == 0 { m * 2f32.powi(-24) } else { (1.0 + m / 1024.0) * 2f32.powi(e - 15) };
            return if v >> 15 == 1 { -x } else { x };
        }
        (i32::from_le_bytes([0, p[i * 3], p[i * 3 + 1], p[i * 3 + 2]]) >> 8) as f32 * unit
    };
    let turn = |i: usize| -> Quat {
        if version < 3 {
            let v: V3 = std::array::from_fn(|k| f32::from(r[i * 3 + k]) / 127.5 - 1.0);
            return [v[0], v[1], v[2], (1.0 - dot(v, v)).max(0.0).sqrt()];
        }
        let mut b = u32::from_le_bytes([r[i * 4], r[i * 4 + 1], r[i * 4 + 2], r[i * 4 + 3]]);
        let most = (b >> 30) as usize;
        let (mut q, mut sum) = ([0f32; 4], 0.0);
        for k in (0..4).rev().filter(|k| *k != most) {
            let v = (b & 511) as f32 / 511.0 * std::f32::consts::FRAC_1_SQRT_2;
            q[k] = if b >> 9 & 1 == 1 { -v } else { v };
            sum += v * v;
            b >>= 10;
        }
        q[most] = (1.0 - sum).max(0.0).sqrt();
        q
    };
    Ok(Splats {
        pos: (0..n).map(|i| std::array::from_fn(|k| place(i * 3 + k))).collect(),
        size: (0..n).map(|i| std::array::from_fn(|k| (f32::from(s[i * 3 + k]) / 16.0 - 10.0).exp())).collect(),
        turn: (0..n).map(turn).collect(),
        color: (0..n)
            .map(|i| {
                let v: V3 = std::array::from_fn(|k| 0.5 + DC * (f32::from(c[i * 3 + k]) / 255.0 - 0.5) / 0.15);
                [v[0], v[1], v[2], f32::from(a[i]) / 255.0]
            })
            .collect(),
        rest: h.chunks_exact(told.max(1) * 3).flat_map(|v| &v[..bands * 3]).map(|v| (f32::from(*v) - 128.0) / 128.0).collect(),
        bands,
    })
}

/// Version 2, which every reader knows.
fn write_spz(s: &Splats) -> Vec<u8> {
    let far = s.pos.iter().flatten().fold(0f32, |a, v| a.max(v.abs()));
    // (24 bits a number: as fine as the farthest one allows)
    let bits = (0..=20u8).rev().find(|b| far * (1u32 << b) as f32 <= 8_388_000.0).unwrap_or(0);
    let mut out = b"NGSP".to_vec();
    out.extend(2u32.to_le_bytes());
    out.extend((s.len() as u32).to_le_bytes());
    out.extend([[0, 3, 8, 15].iter().position(|n| *n == s.bands).unwrap_or(0) as u8, bits, 0, 0]);
    for v in s.pos.iter().flatten() {
        out.extend(&((v * (1u32 << bits) as f32).round() as i32).to_le_bytes()[..3]);
    }
    let b = |v: f32| v.round().clamp(0.0, 255.0) as u8;
    out.extend(s.color.iter().map(|c| to_byte(c[3])));
    out.extend(s.color.iter().flat_map(|c| [c[0], c[1], c[2]]).map(|v| b(((v - 0.5) / DC * 0.15 + 0.5) * 255.0)));
    out.extend(s.size.iter().flatten().map(|v| b((v.max(1e-12).ln() + 10.0) * 16.0)));
    for q in &s.turn {
        let q = one(*q);
        let q = if q[3] < 0.0 { q.map(|v| -v) } else { q };
        out.extend([q[0], q[1], q[2]].map(|v| b((v + 1.0) * 127.5)));
    }
    out.extend(s.rest.iter().map(|v| b(v * 128.0 + 128.0)));
    zip::gzip(&out)
}

// ---------------------------------------------------------------- SOG

fn read_sog(b: &[u8]) -> Result<Splats, String> {
    let files = zip::read(b)?;
    let get = |n: &str| files.iter().find(|(name, _)| name.rsplit('/').next() == Some(n)).map(|(_, b)| b.as_slice());
    let meta: serde_json::Value = serde_json::from_slice(get("meta.json").ok_or("SOG 里没有 meta.json")?).map_err(|e| format!("SOG 读不懂：{e}"))?;
    let version = meta["version"].as_u64().unwrap_or(1);
    if version > 3 {
        return Err(format!("读不了第 {version} 版的 SOG"));
    }
    let pic = |what: &str, i: usize| -> Result<RgbaImage, String> {
        let n = meta[what]["files"][i].as_str().ok_or("SOG 读不懂")?;
        let b = get(n).ok_or_else(|| format!("SOG 里没有 {n}"))?;
        Ok(image::load_from_memory(b).map_err(|e| format!("SOG 的 {n} 读不了：{e}"))?.to_rgba8())
    };
    let nums = |what: &str, k: &str| -> Vec<f32> { meta[what][k].as_array().map(|v| v.iter().filter_map(|x| x.as_f64()).map(|x| x as f32).collect()).unwrap_or_default() };
    let (low, high, size, turn, color) = (pic("means", 0)?, pic("means", 1)?, pic("scales", 0)?, pic("quats", 0)?, pic("sh0", 0)?);
    let room = low.len() / 4;
    let n = meta["count"].as_u64().or(meta["means"]["shape"][0].as_u64()).unwrap_or(0) as usize;
    if n > room || [&high, &size, &turn, &color].iter().any(|p| p.len() != low.len()) {
        return Err("SOG 读不懂".into());
    }
    let (lo, hi) = (nums("means", "mins"), nums("means", "maxs"));
    // (a byte as its value: by a list of 256, or between two ends for each channel)
    let table = |what: &str| -> Result<Box<dyn Fn(u8, usize) -> f32>, String> {
        let (book, lo, hi) = (nums(what, "codebook"), nums(what, "mins"), nums(what, "maxs"));
        if book.len() == 256 {
            return Ok(Box::new(move |v, _| book[v as usize]));
        }
        if lo.len() < 3 || hi.len() < 3 {
            return Err("SOG 读不懂".into());
        }
        Ok(Box::new(move |v, c| lo[c] + (hi[c] - lo[c]) * f32::from(v) / 255.0))
    };
    let (sizes, colors) = (table("scales")?, table("sh0")?);
    if lo.len() < 3 || hi.len() < 3 {
        return Err("SOG 读不懂".into());
    }
    let px = |p: &RgbaImage, i: usize| -> [u8; 4] { std::array::from_fn(|c| p.as_raw()[i * 4 + c]) };
    // (version 1 has its opacity between two ends too, as a logit)
    let solid = |v: u8| match version {
        3 => (f32::from(v) / 204.0).powi(2).min(1.0),
        2 => f32::from(v) / 255.0,
        _ => soft(colors(v, 3)),
    };
    if version < 2 && (nums("sh0", "mins").len() < 4 || nums("sh0", "maxs").len() < 4) {
        return Err("SOG 读不懂".into());
    }
    let mut s = Splats::default();
    for i in 0..n {
        let (l, h) = (px(&low, i), px(&high, i));
        s.pos.push(std::array::from_fn(|c| {
            let v = lo[c] + (hi[c] - lo[c]) * f32::from(u16::from_le_bytes([l[c], h[c]])) / 65535.0;
            v.signum() * (v.abs().exp() - 1.0)
        }));
        let v = px(&size, i);
        s.size.push(std::array::from_fn(|c| sizes(v[c], c).exp()));
        let q = px(&turn, i);
        if version == 3 {
            // (a way to turn about, as long as how far)
            let v = [q[0], q[1], q[2]].map(|v| (f32::from(v) - 128.0) / 127.0);
            let (sin, cos) = (std::f32::consts::FRAC_PI_2 * len(v)).sin_cos();
            let k = if len(v) > 0.0 { sin / len(v) } else { 0.0 };
            s.turn.push([v[0] * k, v[1] * k, v[2] * k, cos]);
        } else {
            let abc = [q[0], q[1], q[2]].map(|v| (f32::from(v) / 255.0 - 0.5) * std::f32::consts::SQRT_2);
            s.turn.push(smallest(abc, q[3].saturating_sub(252) as usize));
        }
        let c = px(&color, i);
        s.color.push([0.5 + DC * colors(c[0], 0), 0.5 + DC * colors(c[1], 1), 0.5 + DC * colors(c[2], 2), solid(c[3])]);
    }
    Ok(s.over())
}

// ---------------------------------------------------------------- the picture

/// One in the picture: where, its shape's inverse, how far it reaches.
struct Blob {
    at: [f32; 2],
    inv: [f32; 3],
    reach: [f32; 2],
    color: [f32; 4],
}

/// A picture of splats over nothing.
pub fn render(s: &Splats, v: &View, w: u32, h: u32) -> RgbaImage {
    render_in(s, v, &s.ball(), w, h)
}

pub fn render_in(s: &Splats, v: &View, b: &Ball, w: u32, h: u32) -> RgbaImage {
    let (w, h) = (w.clamp(1, 8192), h.clamp(1, 8192));
    let cam = Camera::of(v, b, w as f32, h as f32);
    const RUN: usize = 1 << 14;
    const SIDE: usize = 32;
    let made = each(s.len().div_ceil(RUN), |k| {
        let mut out: Vec<(f32, u32, Blob)> = Vec::new();
        for i in k * RUN..((k + 1) * RUN).min(s.len()) {
            let c = s.color[i];
            if c[3] < 1.0 / 255.0 {
                continue;
            }
            let p = cam.seen(s.pos[i]);
            if cam.behind(p) {
                continue;
            }
            let (x, y, near) = cam.spot(p);
            // (its three axes in the picture: how far each moves its middle)
            let m = turned(s.turn[i]);
            let (mut xx, mut xy, mut yy) = (0.3, 0.0, 0.3);
            for a in 0..3 {
                let axis = mul([m[a][0], m[a][1], m[a][2]], s.size[i][a]);
                let (r, u, t) = (dot(axis, cam.right), dot(axis, cam.up), dot(axis, cam.back));
                let (dx, dy) = cam.slide(p, near, [r, u, t]);
                xx += dx * dx;
                xy += dx * dy;
                yy += dy * dy;
            }
            let det = xx * yy - xy * xy;
            if !det.is_finite() || det <= 0.0 {
                continue;
            }
            let reach = [3.0 * xx.sqrt(), 3.0 * yy.sqrt()];
            if x + reach[0] < 0.0 || y + reach[1] < 0.0 || x - reach[0] > w as f32 || y - reach[1] > h as f32 {
                continue;
            }
            let color = match v.shade {
                Shade::Mask => [1.0, 1.0, 1.0, c[3]],
                Shade::Depth => [p[2], 0.0, 0.0, c[3]],
                Shade::Clay | Shade::Wire | Shade::Normal => [0.7, 0.7, 0.7, c[3]],
                Shade::Textured => c.map(|v| v.clamp(0.0, 1.0)),
            };
            out.push((p[2], i as u32, Blob { at: [x, y], inv: [yy / det, -xy / det, xx / det], reach, color }));
        }
        out
    });
    let mut all: Vec<(f32, u32, Blob)> = made.into_iter().flatten().collect();
    // (the nearest first: what is hidden is not worked out)
    all.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    if v.shade == Shade::Depth {
        let (hi, lo) = (all.first().map_or(0.0, |x| x.0), all.last().map_or(0.0, |x| x.0));
        for (_, _, b) in &mut all {
            let v = if hi > lo { 0.1 + 0.9 * (b.color[0] - lo) / (hi - lo) } else { 1.0 };
            b.color = [v, v, v, b.color[3]];
        }
    }
    let (tw, th) = ((w as usize).div_ceil(SIDE), (h as usize).div_ceil(SIDE));
    let mut bins: Vec<Vec<u32>> = vec![Vec::new(); tw * th];
    for (i, (_, _, b)) in all.iter().enumerate() {
        let span = |k: usize, n: u32| ((b.at[k] - b.reach[k]).max(0.0) as usize / SIDE, ((b.at[k] + b.reach[k]).min(n as f32 - 1.0).max(0.0)) as usize / SIDE);
        let ((x0, x1), (y0, y1)) = (span(0, w), span(1, h));
        for y in y0..=y1 {
            for x in x0..=x1 {
                bins[y * tw + x].push(i as u32);
            }
        }
    }
    let tiles = each(tw * th, |t| {
        let (ox, oy) = ((t % tw * SIDE) as f32, (t / tw * SIDE) as f32);
        let mut px = vec![[0f32, 0.0, 0.0, 1.0]; SIDE * SIDE];
        let mut open = SIDE * SIDE;
        for i in &bins[t] {
            let b = &all[*i as usize].2;
            let span = |k: usize, o: f32| (((b.at[k] - b.reach[k] - o - 0.5).ceil().max(0.0)) as usize, (b.at[k] + b.reach[k] - o + 0.5).floor().clamp(0.0, SIDE as f32) as usize);
            let ((x0, x1), (y0, y1)) = (span(0, ox), span(1, oy));
            for y in y0..y1 {
                let dy = oy + y as f32 + 0.5 - b.at[1];
                for x in x0..x1 {
                    let p = &mut px[y * SIDE + x];
                    if p[3] < 1.0 / 512.0 {
                        continue;
                    }
                    let dx = ox + x as f32 + 0.5 - b.at[0];
                    let d = b.inv[0] * dx * dx + 2.0 * b.inv[1] * dx * dy + b.inv[2] * dy * dy;
                    if d > 9.0 {
                        continue;
                    }
                    let a = b.color[3] * (-0.5 * d).exp();
                    (0..3).for_each(|c| p[c] += b.color[c] * a * p[3]);
                    p[3] *= 1.0 - a;
                    open -= usize::from(p[3] < 1.0 / 512.0);
                }
            }
            if open == 0 {
                break;
            }
        }
        px
    });
    RgbaImage::from_fn(w, h, |x, y| {
        let (x, y) = (x as usize, y as usize);
        let p = tiles[y / SIDE * tw + x / SIDE][y % SIDE * SIDE + x % SIDE];
        let a = 1.0 - p[3];
        if a < 1.0 / 255.0 {
            return Rgba([0; 4]);
        }
        Rgba([to_byte(p[0] / a), to_byte(p[1] / a), to_byte(p[2] / a), if a > 0.99 { 255 } else { to_byte(a) }])
    })
}
