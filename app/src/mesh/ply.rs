//! PLY, text and binary (either order of bytes): vertices with normals, colours and UVs, faces of any number of corners.
//! `Table` is its elements read bare: Gaussian splats are a PLY of vertices with other properties (see `splat`).

use super::math::*;
use super::obj::{linear, screen};
use super::{Part, Scene, ops, stl};

#[derive(Clone, Copy, PartialEq)]
enum Way {
    Text,
    Little,
    Big,
}

#[derive(Clone, Copy)]
struct Num {
    size: usize,
    kind: u8,
}

fn num(name: &str) -> Option<Num> {
    let (size, kind) = match name {
        "char" | "int8" => (1, b'i'),
        "uchar" | "uint8" => (1, b'u'),
        "short" | "int16" => (2, b'i'),
        "ushort" | "uint16" => (2, b'u'),
        "int" | "int32" => (4, b'i'),
        "uint" | "uint32" => (4, b'u'),
        "float" | "float32" => (4, b'f'),
        "double" | "float64" => (8, b'f'),
        _ => return None,
    };
    Some(Num { size, kind })
}

struct Prop {
    name: String,
    ty: Num,
    /// A list: the type of its length.
    list: Option<Num>,
}

/// An element: how many, and by property its values (lists: only the first list property, all entries).
pub struct Element {
    pub name: String,
    pub count: usize,
    pub names: Vec<String>,
    /// Whether the property's values are bytes (a colour of 0–255).
    pub bytes: Vec<bool>,
    pub cols: Vec<Vec<f32>>,
    pub lists: Vec<Vec<u32>>,
    /// Lists of numbers that are not whole (a face's `texcoord`).
    pub loose: Vec<Vec<f32>>,
}

impl Element {
    pub fn col(&self, name: &str) -> Option<&[f32]> {
        self.names.iter().position(|n| n == name).map(|i| self.cols[i].as_slice())
    }
    fn is_byte(&self, name: &str) -> bool {
        self.names.iter().position(|n| n == name).is_some_and(|i| self.bytes[i])
    }
}

/// Whether a PLY holds Gaussian splats.
pub fn is_splat(b: &[u8]) -> bool {
    let head = &b[..b.len().min(8192)];
    let end = head.windows(10).position(|w| w == b"end_header").unwrap_or(head.len());
    b.starts_with(b"ply") && (head[..end].windows(6).any(|w| w == b"f_dc_0") || head[..end].windows(15).any(|w| w == b"packed_position"))
}

pub fn elements(b: &[u8]) -> Result<Vec<Element>, String> {
    let end = b.windows(10).position(|w| w == b"end_header").ok_or("PLY 没有头")?;
    let head = String::from_utf8_lossy(&b[..end]).into_owned();
    let mut at = end + 10;
    while b.get(at).is_some_and(|c| *c != b'\n') {
        at += 1;
    }
    at += 1;
    let mut way = Way::Text;
    let mut all: Vec<(String, usize, Vec<Prop>)> = Vec::new();
    for l in head.lines() {
        let w: Vec<&str> = l.split_ascii_whitespace().collect();
        match w.as_slice() {
            ["format", f, ..] => {
                way = match *f {
                    "ascii" => Way::Text,
                    "binary_little_endian" => Way::Little,
                    _ => Way::Big,
                }
            }
            ["element", name, n] => all.push(((*name).to_owned(), n.parse().map_err(|_| "PLY 的头读不懂")?, Vec::new())),
            ["property", "list", n, ty, name] => {
                let (Some(n), Some(ty)) = (num(n), num(ty)) else { return Err("PLY 的头读不懂".into()) };
                all.last_mut().ok_or("PLY 的头读不懂")?.2.push(Prop { name: (*name).to_owned(), ty, list: Some(n) });
            }
            ["property", ty, name] => all.last_mut().ok_or("PLY 的头读不懂")?.2.push(Prop { name: (*name).to_owned(), ty: num(ty).ok_or("PLY 的头读不懂")?, list: None }),
            _ => {}
        }
    }
    let text = if way == Way::Text { String::from_utf8_lossy(b.get(at..).unwrap_or_default()).into_owned() } else { String::new() };
    let mut words = text.split_ascii_whitespace();
    let mut next = |ty: Num| -> Option<f64> {
        if way == Way::Text {
            return words.next()?.parse().ok();
        }
        let raw = b.get(at..at + ty.size)?;
        at += ty.size;
        let mut x = [0u8; 8];
        x[..ty.size].copy_from_slice(raw);
        if way == Way::Big {
            x[..ty.size].reverse();
        }
        let u = u64::from_le_bytes(x);
        Some(match (ty.kind, ty.size) {
            (b'f', 4) => f64::from(f32::from_bits(u as u32)),
            (b'f', _) => f64::from_bits(u),
            (b'i', 1) => f64::from(u as u8 as i8),
            (b'i', 2) => f64::from(u as u16 as i16),
            (b'i', _) => f64::from(u as u32 as i32),
            _ => u as f64,
        })
    };
    let mut out = Vec::new();
    for (name, count, props) in all {
        let singles: Vec<&Prop> = props.iter().filter(|p| p.list.is_none()).collect();
        // (every value takes a byte at least: a count the file cannot hold asks for no memory and no turns)
        let room = count.min(b.len() / props.len().max(1));
        let mut e = Element {
            name,
            count,
            names: singles.iter().map(|p| p.name.clone()).collect(),
            bytes: singles.iter().map(|p| p.ty.size == 1).collect(),
            cols: singles.iter().map(|_| Vec::with_capacity(room)).collect(),
            lists: Vec::new(),
            loose: Vec::new(),
        };
        for _ in 0..if props.is_empty() { 0 } else { count } {
            let mut k = 0;
            for p in &props {
                const SHORT: &str = "PLY 不完整";
                match p.list {
                    None => {
                        let v = next(p.ty).ok_or(SHORT)?;
                        // (four numbers in 32 bits: the bits as they are)
                        e.cols[k].push(if p.name.starts_with("packed_") { f32::from_bits(v as u32) } else { v as f32 });
                        k += 1;
                    }
                    Some(n) => {
                        let n = next(n).ok_or(SHORT)? as usize;
                        let v = (0..n).map(|_| next(p.ty)).collect::<Option<Vec<f64>>>().ok_or(SHORT)?;
                        if p.name.starts_with("vertex_ind") {
                            e.lists.push(v.into_iter().map(|x| x as u32).collect());
                        } else if p.name == "texcoord" {
                            e.loose.push(v.into_iter().map(|x| x as f32).collect());
                        }
                    }
                }
            }
        }
        out.push(e);
    }
    Ok(out)
}

pub fn read(b: &[u8]) -> Result<Scene, String> {
    if is_splat(b) {
        return Err("这是高斯泼溅，不是网格".into());
    }
    let all = elements(b)?;
    let v = all.iter().find(|e| e.name == "vertex").ok_or("PLY 里没有顶点")?;
    let col = |n: &[&str]| n.iter().find_map(|n| v.col(n));
    let (Some(x), Some(y), Some(z)) = (v.col("x"), v.col("y"), v.col("z")) else { return Err("PLY 里没有顶点的坐标".into()) };
    let mut p = Part { pos: (0..v.count).map(|i| [x[i], y[i], z[i]]).collect(), ..Part::default() };
    if let (Some(a), Some(b), Some(c)) = (v.col("nx"), v.col("ny"), v.col("nz")) {
        p.normals = (0..v.count).map(|i| unit([a[i], b[i], c[i]])).collect();
    }
    if let (Some(r), Some(g), Some(b)) = (col(&["red", "diffuse_red", "r"]), col(&["green", "diffuse_green", "g"]), col(&["blue", "diffuse_blue", "b"])) {
        let s = if v.is_byte("red") || v.is_byte("diffuse_red") || v.is_byte("r") { 1.0 / 255.0 } else { 1.0 };
        let a = col(&["alpha", "a"]);
        p.colors = (0..v.count).map(|i| [linear(r[i] * s), linear(g[i] * s), linear(b[i] * s), a.map_or(1.0, |a| a[i] * s)]).collect();
    }
    if let (Some(s), Some(t)) = (col(&["s", "u", "texture_u"]), col(&["t", "v", "texture_v"])) {
        p.uv = (0..v.count).map(|i| [s[i], 1.0 - t[i]]).collect();
    }
    let Some(faces) = all.iter().find(|e| e.name == "face").filter(|f| f.count > 0) else { return Err("PLY 里只有点，没有面".into()) };
    for f in faces.lists.iter().filter(|f| f.len() >= 3 && f.iter().all(|i| (*i as usize) < v.count)) {
        p.tris.extend((1..f.len() - 1).map(|i| [f[0], f[i], f[i + 1]]));
    }
    if p.normals.is_empty() {
        ops::creased(&mut p, stl::SHARP);
    }
    Ok(Scene::of(p))
}

/// Binary, one list of vertices for the whole scene (PLY has no materials: the colour of each vertex, its picture's
/// where it has one).
pub fn write(s: &Scene) -> Vec<u8> {
    let n = s.vertices();
    let has = |f: &dyn Fn(&Part) -> bool| s.parts.iter().all(f);
    let (normals, uv) = (has(&|p| !p.normals.is_empty()), has(&|p| !p.uv.is_empty()));
    let colored = s.parts.iter().any(|p| !p.colors.is_empty() || p.material.is_some());
    let mut h = format!("ply\nformat binary_little_endian 1.0\ncomment Korat\nelement vertex {n}\nproperty float x\nproperty float y\nproperty float z\n");
    if normals {
        h += "property float nx\nproperty float ny\nproperty float nz\n";
    }
    if uv {
        h += "property float s\nproperty float t\n";
    }
    if colored {
        h += "property uchar red\nproperty uchar green\nproperty uchar blue\nproperty uchar alpha\n";
    }
    h += &format!("element face {}\nproperty list uchar uint vertex_indices\nend_header\n", s.faces());
    let mut out = h.into_bytes();
    let mut from = 0u32;
    let mut faces: Vec<u8> = Vec::with_capacity(s.faces() * 13);
    for p in &s.parts {
        let colors = if colored { ops::vertex_colors(s, p) } else { Vec::new() };
        for i in 0..p.pos.len() {
            let mut put = |v: &[f32]| v.iter().for_each(|x| out.extend(x.to_le_bytes()));
            put(&p.pos[i]);
            if normals {
                put(&p.normals[i]);
            }
            if uv {
                put(&[p.uv[i][0], 1.0 - p.uv[i][1]]);
            }
            if let Some(c) = colors.get(i) {
                out.extend([screen(c[0]), screen(c[1]), screen(c[2]), c[3]].map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8));
            }
        }
        for t in &p.tris {
            faces.push(3);
            t.iter().for_each(|i| faces.extend((i + from).to_le_bytes()));
        }
        from += p.pos.len() as u32;
    }
    out.extend(faces);
    out
}
