//! glTF 2.0: `.glb`, and `.gltf` with its files beside it or in it. The scene's nodes are put in place, a skinned mesh
//! stands as its bones do before any animation, and moves as the first one has it. Meshes packed by meshopt are unpacked
//! (`meshopt`); KTX2 pictures are kept and not drawn, Draco's meshes refused by name.

use std::collections::HashMap;
use std::sync::Arc;

use serde_json::{Map, Value, json};

use super::bones::{self, Bones, Clip, Stand, Track, Way, What};
use super::math::*;
use super::rig::{self, Held, Node, Rig, Skin};
use super::{Alpha, Material, Part, Scene, Tex, meshopt};

struct File<'a> {
    v: Value,
    buffers: Vec<Vec<u8>>,
    /// The views that were packed (`meshopt`), by their number.
    unpacked: HashMap<usize, Vec<u8>>,
    beside: &'a dyn Fn(&str) -> Option<Vec<u8>>,
}

fn list<'a>(v: &'a Value, key: &str) -> &'a [Value] {
    v[key].as_array().map(Vec::as_slice).unwrap_or_default()
}
fn index(v: &Value) -> Option<usize> {
    v.as_u64().map(|x| x as usize)
}
fn floats<const N: usize>(v: &Value) -> Option<[f32; N]> {
    let a = v.as_array().filter(|a| a.len() == N)?;
    Some(std::array::from_fn(|i| a[i].as_f64().unwrap_or(0.0) as f32))
}

/// The bytes of a `data:` address, or of a file beside.
fn fetch(uri: &str, beside: &dyn Fn(&str) -> Option<Vec<u8>>) -> Result<Vec<u8>, String> {
    if let Some(rest) = uri.strip_prefix("data:") {
        let (_, data) = rest.split_once(',').ok_or("里面的 data: 地址坏了")?;
        return base64(data).ok_or_else(|| "里面的 base64 坏了".into());
    }
    // (%20 and the like)
    let (mut name, mut at) = (Vec::new(), 0);
    while let Some(c) = uri.as_bytes().get(at) {
        let hex = uri.get(at + 1..at + 3).filter(|_| *c == b'%').and_then(|h| u8::from_str_radix(h, 16).ok());
        name.push(hex.unwrap_or(*c));
        at += if hex.is_some() { 3 } else { 1 };
    }
    let name = String::from_utf8_lossy(&name).into_owned();
    beside(&name).ok_or_else(|| format!("少了它旁边的文件 {name}（GLB 才是一个文件装全的）"))
}

/// A move, a turn and a size as one.
fn own((t, r, s): (V3, Quat, V3)) -> M4 {
    times(&times(&moved(t), &turned(r)), &scaled(s))
}

fn base64(s: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(s.len() / 4 * 3);
    let (mut held, mut bits) = (0u32, 0);
    for c in s.bytes().filter(|c| !c.is_ascii_whitespace() && *c != b'=') {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => return None,
        };
        held = held << 6 | u32::from(v);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((held >> bits) as u8);
        }
    }
    Some(out)
}

pub fn read(b: &[u8], beside: &dyn Fn(&str) -> Option<Vec<u8>>) -> Result<Scene, String> {
    Ok(rig(b, beside, false)?.scene(None))
}

/// Its mesh as it was bound and what moves it, with every movement as it was keyed.
pub fn apart(b: &[u8], beside: &dyn Fn(&str) -> Option<Vec<u8>>) -> Result<(Scene, Option<Bones>), String> {
    let f = file(b, beside)?;
    let r = f.rig(false)?;
    let rests: Vec<Stand> = list(&f.v, "nodes").iter().zip(&r.nodes).map(|(n, node)| if n["matrix"].is_array() { bones::stand(&node.rest) } else { File::stands(n) }).collect();
    Ok(bones::of(&r, &rests, Some(f.clips(r.nodes.len(), usize::MAX)?)))
}

/// How meshopt packed a view.
fn packed(v: &Value) -> Option<&Value> {
    ["EXT_meshopt_compression", "KHR_meshopt_compression"].iter().map(|k| &v["extensions"][*k]).find(|v| v.is_object())
}

/// All of it: nodes, meshes, bones, and (`moving`) its first animation.
pub fn rig(b: &[u8], beside: &dyn Fn(&str) -> Option<Vec<u8>>, moving: bool) -> Result<Rig, String> {
    file(b, beside)?.rig(moving)
}

fn file<'a>(b: &[u8], beside: &'a dyn Fn(&str) -> Option<Vec<u8>>) -> Result<File<'a>, String> {
    let (mut text, mut bin) = (b, None);
    if b.starts_with(b"glTF") {
        text = &[];
        let mut at = 12;
        while let Some(head) = b.get(at..at + 8) {
            let size = u32::from_le_bytes(head[..4].try_into().unwrap()) as usize;
            let body = &b[at + 8..(at + 8).saturating_add(size).min(b.len())];
            match &head[4..8] {
                b"JSON" => text = body,
                b"BIN\0" if bin.is_none() => bin = Some(body.to_vec()),
                _ => {}
            }
            at = (at + 8).saturating_add(size);
        }
    }
    let v: Value = serde_json::from_slice(text).map_err(|e| format!("glTF 读不懂：{e}"))?;
    // (KHR_mesh_quantization, KHR_texture_transform and the materials' own are read, or change nothing that matters)
    for e in list(&v, "extensionsRequired").iter().filter_map(Value::as_str) {
        match e {
            "KHR_draco_mesh_compression" => return Err("网格用 Draco 压缩过：导出时关掉 Draco，或用转格式的 API 节点转一次".into()),
            _ => {}
        }
    }
    let mut buffers = Vec::new();
    for x in list(&v, "buffers") {
        buffers.push(match x["uri"].as_str() {
            Some(u) => fetch(u, beside)?,
            // (one that is only there for who cannot unpack holds nothing)
            None if packed(x).is_some() => Vec::new(),
            None => bin.take().unwrap_or_default(),
        });
    }
    let mut f = File { v, buffers, unpacked: HashMap::new(), beside };
    for (i, view) in list(&f.v, "bufferViews").iter().enumerate() {
        let Some(p) = packed(view) else { continue };
        let bad = || "网格的 meshopt 压缩坏了".to_owned();
        let at = |k: &str| index(&p[k]);
        let from = at("byteOffset").unwrap_or(0);
        let data = at("buffer").and_then(|b| f.buffers.get(b)).and_then(|b| b.get(from..from.checked_add(at("byteLength")?)?)).ok_or_else(bad)?;
        let made = meshopt::unpack(data, at("count").ok_or_else(bad)?, at("byteStride").ok_or_else(bad)?, p["mode"].as_str().unwrap_or_default(), p["filter"].as_str().unwrap_or("NONE")).ok_or_else(bad)?;
        f.unpacked.insert(i, made);
    }
    Ok(f)
}

impl File<'_> {
    fn view(&self, i: usize) -> Option<(&[u8], usize)> {
        let v = self.v["bufferViews"].get(i)?;
        if let Some(b) = self.unpacked.get(&i) {
            return Some((b, index(&v["byteStride"]).unwrap_or(0)));
        }
        let from = index(&v["byteOffset"]).unwrap_or(0);
        let all = self.buffers.get(index(&v["buffer"])?)?;
        Some((all.get(from..from.checked_add(index(&v["byteLength"])?)?)?, index(&v["byteStride"]).unwrap_or(0)))
    }

    /// An accessor's items, `N` numbers each, whole numbers brought to 0–1 (or −1–1) where it says so.
    fn numbers<const N: usize>(&self, i: usize) -> Result<Vec<[f32; N]>, String> {
        let a = &self.v["accessors"][i];
        let broken = || format!("第 {i} 个 accessor 坏了");
        let count = index(&a["count"]).ok_or_else(broken)?;
        let wide = match a["type"].as_str().unwrap_or_default() {
            "SCALAR" => 1,
            "VEC2" => 2,
            "VEC3" => 3,
            "VEC4" => 4,
            "MAT4" => 16,
            _ => return Err(broken()),
        };
        let whole = a["normalized"].as_bool().unwrap_or(false);
        let kind = a["componentType"].as_u64().unwrap_or(0);
        let items = |view: usize, from: usize, kind: u64, count: usize, wide: usize, whole: bool| -> Option<Vec<[f32; N]>> {
            let (b, stride) = self.view(view)?;
            let size = match kind {
                5120 | 5121 => 1,
                5122 | 5123 => 2,
                5125 | 5126 => 4,
                _ => return None,
            };
            let stride = if stride > 0 { stride } else { size * wide };
            if count > 0 && from.checked_add(stride.checked_mul(count - 1)?)?.checked_add(size * wide)? > b.len() {
                return None;
            }
            let one = |at: usize| -> f32 {
                match kind {
                    5120 if whole => (f32::from(b[at] as i8) / 127.0).max(-1.0),
                    5120 => f32::from(b[at] as i8),
                    5121 if whole => f32::from(b[at]) / 255.0,
                    5121 => f32::from(b[at]),
                    5122 if whole => (f32::from(i16::from_le_bytes([b[at], b[at + 1]])) / 32767.0).max(-1.0),
                    5122 => f32::from(i16::from_le_bytes([b[at], b[at + 1]])),
                    5123 if whole => f32::from(u16::from_le_bytes([b[at], b[at + 1]])) / 65535.0,
                    5123 => f32::from(u16::from_le_bytes([b[at], b[at + 1]])),
                    5125 => u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]) as f32,
                    _ => f32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]),
                }
            };
            Some((0..count).map(|k| std::array::from_fn(|c| if c < wide { one(from + k * stride + c * size) } else { f32::from(u8::from(N == 4 && c == 3)) })).collect())
        };
        let mut out = match index(&a["bufferView"]) {
            Some(v) => items(v, index(&a["byteOffset"]).unwrap_or(0), kind, count, wide, whole).ok_or_else(broken)?,
            None if count < 1 << 24 => vec![[0.0; N]; count],
            None => return Err(broken()),
        };
        let s = &a["sparse"];
        if s.is_object() {
            let n = index(&s["count"]).ok_or_else(broken)?;
            let at = self.whole(&s["indices"], n).ok_or_else(broken)?;
            let values = items(index(&s["values"]["bufferView"]).ok_or_else(broken)?, index(&s["values"]["byteOffset"]).unwrap_or(0), kind, n, wide, whole).ok_or_else(broken)?;
            for (i, v) in at.into_iter().zip(values) {
                *out.get_mut(i as usize).ok_or_else(broken)? = v;
            }
        }
        Ok(out)
    }

    /// `n` whole numbers where `v` (an accessor, or a sparse one's indices) has them.
    fn whole(&self, v: &Value, n: usize) -> Option<Vec<u32>> {
        let (b, stride) = self.view(index(&v["bufferView"])?)?;
        let from = index(&v["byteOffset"]).unwrap_or(0);
        let size = match v["componentType"].as_u64()? {
            5121 => 1,
            5123 => 2,
            5125 => 4,
            _ => return None,
        };
        let stride = if stride > 0 { stride } else { size };
        if n > 0 && from.checked_add(stride.checked_mul(n - 1)?)?.checked_add(size)? > b.len() {
            return None;
        }
        Some((0..n).map(|k| b[from + k * stride..][..size].iter().rev().fold(0u32, |a, x| a << 8 | u32::from(*x))).collect())
    }

    /// A node's own move, turn and size.
    fn stands(node: &Value) -> (V3, Quat, V3) {
        (floats(&node["translation"]).unwrap_or([0.0; 3]), floats(&node["rotation"]).unwrap_or([0.0, 0.0, 0.0, 1.0]), floats(&node["scale"]).unwrap_or([1.0; 3]))
    }

    fn rig(&self, moving: bool) -> Result<Rig, String> {
        let nodes = list(&self.v, "nodes");
        let mut out = Rig { moves: list(&self.v, "animations").len(), ..Rig::default() };
        self.pictures(&mut out)?;
        out.materials = list(&self.v, "materials").iter().map(|m| self.material(m)).collect();
        for n in nodes {
            let rest = match floats::<16>(&n["matrix"]) {
                Some(m) => std::array::from_fn(|c| std::array::from_fn(|r| m[c * 4 + r])),
                None => own(Self::stands(n)),
            };
            out.nodes.push(Node { name: n["name"].as_str().unwrap_or_default().to_owned(), rest, ..Node::default() });
        }
        let roots: Vec<usize> = match self.v["scenes"].get(index(&self.v["scene"]).unwrap_or(0)) {
            Some(s) => list(s, "nodes").iter().filter_map(index).collect(),
            None => {
                let held: std::collections::HashSet<usize> = nodes.iter().flat_map(|n| list(n, "children").iter().filter_map(index)).collect();
                (0..nodes.len()).filter(|i| !held.contains(i)).collect()
            }
        };
        let mut order = Vec::new();
        let mut todo: Vec<(usize, Option<usize>)> = roots.into_iter().rev().map(|r| (r, None)).collect();
        while let Some((i, up)) = todo.pop() {
            let Some(n) = out.nodes.get_mut(i).filter(|n| !n.there) else { continue };
            (n.there, n.up) = (true, up);
            order.push(i);
            todo.extend(list(&nodes[i], "children").iter().rev().filter_map(index).map(|c| (c, Some(i))));
        }
        for s in list(&self.v, "skins") {
            let back = index(&s["inverseBindMatrices"]).map(|i| self.numbers::<16>(i)).transpose()?;
            let joints = list(s, "joints").iter().enumerate().map(|(k, j)| {
                let back = back.as_ref().and_then(|b| b.get(k)).map_or(ONE, |b| std::array::from_fn(|c| std::array::from_fn(|r| b[c * 4 + r])));
                (index(j).unwrap_or(usize::MAX), back)
            });
            out.skins.push(Skin { joints: joints.collect() });
        }
        for i in order {
            let n = &nodes[i];
            let Some(mesh) = index(&n["mesh"]).and_then(|m| self.v["meshes"].get(m)) else { continue };
            let name = n["name"].as_str().or(mesh["name"].as_str()).unwrap_or_default();
            for p in list(mesh, "primitives") {
                if let Some(mut part) = self.part(p, mesh, n)? {
                    part.name = name.to_owned();
                    out.held.push(self.pulled(part, p, i, index(&n["skin"]))?);
                }
            }
        }
        if moving {
            self.moves(&mut out.nodes)?;
        }
        Ok(out)
    }

    /// Its movements as they are keyed, by its nodes. (What blends shapes is not among them.)
    fn clips(&self, nodes: usize, most: usize) -> Result<Vec<Clip>, String> {
        let mut out = Vec::new();
        for (k, a) in list(&self.v, "animations").iter().enumerate().take(most) {
            let mut c = Clip { name: a["name"].as_str().map_or_else(|| format!("animation_{k}"), str::to_owned), tracks: Vec::new() };
            for ch in list(a, "channels") {
                let (Some(bone), Some(s)) = (index(&ch["target"]["node"]).filter(|n| *n < nodes), index(&ch["sampler"]).and_then(|s| a["samplers"].get(s))) else { continue };
                let what = match ch["target"]["path"].as_str() {
                    Some("translation") => What::Move,
                    Some("rotation") => What::Turn,
                    Some("scale") => What::Size,
                    _ => continue,
                };
                let (Some(times), Some(values)) = (index(&s["input"]), index(&s["output"])) else { continue };
                let way = match s["interpolation"].as_str() {
                    Some("STEP") => Way::Step,
                    Some("CUBICSPLINE") => Way::Cubic,
                    _ => Way::Linear,
                };
                let (times, mut values) = (self.numbers::<1>(times)?, self.numbers::<4>(values)?);
                values.truncate(times.len() * if way == Way::Cubic { 3 } else { 1 });
                if what != What::Turn {
                    values.iter_mut().for_each(|v| v[3] = 0.0);
                }
                let track = Track { bone, what, way, times: times.into_iter().map(|t| t[0]).collect(), values };
                if track.sound(nodes) {
                    c.tracks.push(track);
                }
            }
            out.push(c);
        }
        Ok(out)
    }

    /// Where the first animation has each node, moment by moment.
    fn moves(&self, nodes: &mut [Node]) -> Result<(), String> {
        let Some(clip) = self.clips(nodes.len(), 1)?.pop() else { return Ok(()) };
        let mut tracks: HashMap<usize, Vec<Track>> = HashMap::new();
        let end = clip.long();
        clip.tracks.into_iter().for_each(|t| tracks.entry(t.bone).or_default().push(t));
        let count = rig::moments(f64::from(end), tracks.len());
        for (node, tracks) in tracks {
            let rest = Self::stands(&list(&self.v, "nodes")[node]);
            nodes[node].frames = (0..count)
                .map(|f| {
                    let t = (f as f64 / rig::RATE) as f32;
                    bones::matrix(&tracks.iter().fold(rest, |now, k| k.on(now, t)))
                })
                .collect();
        }
        Ok(())
    }

    fn part(&self, p: &Value, mesh: &Value, node: &Value) -> Result<Option<Part>, String> {
        if p["extensions"]["KHR_draco_mesh_compression"].is_object() && index(&p["attributes"]["POSITION"]).is_none_or(|i| index(&self.v["accessors"][i]["bufferView"]).is_none()) {
            return Err("网格用 Draco 压缩过：导出时关掉 Draco".into());
        }
        let mode = p["mode"].as_u64().unwrap_or(4);
        let Some(pos) = index(&p["attributes"]["POSITION"]).filter(|_| (4..=6).contains(&mode)) else { return Ok(None) };
        let mut out = Part { pos: self.numbers(pos)?, material: index(&p["material"]), ..Part::default() };
        if let Some(i) = index(&p["attributes"]["NORMAL"]) {
            out.normals = self.numbers(i)?;
        }
        // (the one set of UVs kept is the base colour's)
        let base = p["material"].as_u64().map(|m| &self.v["materials"][m as usize]["pbrMetallicRoughness"]["baseColorTexture"]);
        let moved = base.map(|t| &t["extensions"]["KHR_texture_transform"]).filter(|t| t.is_object());
        let set = moved.and_then(|t| index(&t["texCoord"])).or_else(|| base.and_then(|t| index(&t["texCoord"]))).unwrap_or(0);
        if let Some(i) = index(&p["attributes"][format!("TEXCOORD_{set}")]).or_else(|| index(&p["attributes"]["TEXCOORD_0"])) {
            out.uv = self.numbers(i)?;
            if let Some(t) = moved {
                let ([ox, oy], [sx, sy]) = (floats(&t["offset"]).unwrap_or([0.0; 2]), floats(&t["scale"]).unwrap_or([1.0; 2]));
                let (s, c) = (t["rotation"].as_f64().unwrap_or(0.0) as f32).sin_cos();
                for uv in &mut out.uv {
                    let (u, v) = (uv[0] * sx, uv[1] * sy);
                    *uv = [c * u + s * v + ox, -s * u + c * v + oy];
                }
            }
        }
        if let Some(i) = index(&p["attributes"]["COLOR_0"]) {
            out.colors = self.numbers(i)?;
        }
        // (shapes it is blended of, as they stand)
        let weights: Vec<f32> = [&node["weights"], &mesh["weights"]].into_iter().find_map(|w| w.as_array()).map(|w| w.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect()).unwrap_or_default();
        for (t, w) in list(p, "targets").iter().zip(weights).filter(|(_, w)| *w != 0.0) {
            for (key, to) in [("POSITION", &mut out.pos), ("NORMAL", &mut out.normals)] {
                if let Some(i) = index(&t[key]) {
                    self.numbers::<3>(i)?.into_iter().zip(to).for_each(|(d, p)| *p = add(*p, mul(d, w)));
                }
            }
        }
        let n = out.pos.len();
        let ids: Vec<u32> = match index(&p["indices"]) {
            Some(i) => {
                let a = &self.v["accessors"][i];
                self.whole(a, index(&a["count"]).unwrap_or(0)).ok_or("面的索引坏了")?
            }
            None => (0..n as u32).collect(),
        };
        out.tris = match mode {
            4 => ids.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect(),
            5 => ids.windows(3).enumerate().map(|(k, t)| if k % 2 == 0 { [t[0], t[1], t[2]] } else { [t[1], t[0], t[2]] }).collect(),
            _ => ids.windows(2).skip(1).map(|t| [ids[0], t[0], t[1]]).collect(),
        };
        out.tris.retain(|t| t[0] != t[1] && t[1] != t[2] && t[0] != t[2]);
        Ok(Some(out))
    }

    /// The part on its node, with what pulls at its vertices.
    fn pulled(&self, part: Part, p: &Value, node: usize, skin: Option<usize>) -> Result<Held, String> {
        let (mut from, mut pulls) = (Vec::new(), Vec::new());
        let mut sets = Vec::new();
        for k in 0..2 {
            if let (Some(_), Some(j), Some(w)) = (skin, index(&p["attributes"][format!("JOINTS_{k}")]), index(&p["attributes"][format!("WEIGHTS_{k}")])) {
                sets.push((self.numbers::<4>(j)?, self.numbers::<4>(w)?));
            }
        }
        if !sets.is_empty() {
            for i in 0..part.pos.len() {
                from.push(pulls.len() as u32);
                for (j, w) in &sets {
                    if let (Some(j), Some(w)) = (j.get(i), w.get(i)) {
                        pulls.extend((0..4).filter(|c| w[*c] > 0.0).map(|c| (j[c] as u32, w[c])));
                    }
                }
            }
            from.push(pulls.len() as u32);
        }
        Ok(Held { part, node, skin: skin.filter(|_| !sets.is_empty()), from, pulls })
    }

    fn pictures(&self, out: &mut Rig) -> Result<(), String> {
        for (i, x) in list(&self.v, "images").iter().enumerate() {
            let bytes = match (x["uri"].as_str(), index(&x["bufferView"])) {
                (Some(u), _) => fetch(u, self.beside)?,
                (None, Some(v)) => self.view(v).ok_or("里面的贴图坏了")?.0.to_vec(),
                _ => Vec::new(),
            };
            let name = x["name"].as_str().filter(|n| !n.is_empty()).map(str::to_owned).unwrap_or_else(|| format!("texture_{i}"));
            out.images.push(Arc::new(Tex::of(&name, bytes)));
        }
        Ok(())
    }

    fn material(&self, m: &Value) -> Material {
        let tex = |v: &Value| -> Option<usize> {
            let t = &self.v["textures"][index(&v["index"])?];
            // (KTX2's is kept as it is and not drawn: one of the others where there is one)
            index(&t["extensions"]["EXT_texture_webp"]["source"]).or_else(|| index(&t["source"])).or_else(|| index(&t["extensions"]["KHR_texture_basisu"]["source"]))
        };
        let p = &m["pbrMetallicRoughness"];
        // (the older way of telling a material, still written by some)
        let old = &m["extensions"]["KHR_materials_pbrSpecularGlossiness"];
        let glow = m["extensions"]["KHR_materials_emissive_strength"]["emissiveStrength"].as_f64().unwrap_or(1.0) as f32;
        let mut out = Material {
            name: m["name"].as_str().unwrap_or_default().to_owned(),
            base: floats(&p["baseColorFactor"]).unwrap_or([1.0; 4]),
            base_tex: tex(&p["baseColorTexture"]),
            normal_tex: tex(&m["normalTexture"]),
            metal_tex: tex(&p["metallicRoughnessTexture"]),
            glow: mul(floats(&m["emissiveFactor"]).unwrap_or([0.0; 3]), glow),
            glow_tex: tex(&m["emissiveTexture"]),
            shade_tex: tex(&m["occlusionTexture"]),
            metallic: p["metallicFactor"].as_f64().unwrap_or(1.0) as f32,
            roughness: p["roughnessFactor"].as_f64().unwrap_or(1.0) as f32,
            alpha: match m["alphaMode"].as_str() {
                Some("MASK") => Alpha::Cut(m["alphaCutoff"].as_f64().unwrap_or(0.5) as f32),
                Some("BLEND") => Alpha::Blend,
                _ => Alpha::Solid,
            },
            both_sides: m["doubleSided"].as_bool().unwrap_or(false),
            was: floats(&m["extras"]["koratColor"]),
        };
        if old.is_object() && !p.is_object() {
            out.base = floats(&old["diffuseFactor"]).unwrap_or([1.0; 4]);
            out.base_tex = tex(&old["diffuseTexture"]);
            (out.metallic, out.roughness) = (0.0, 1.0 - old["glossinessFactor"].as_f64().unwrap_or(1.0) as f32 * 0.5);
        }
        out
    }
}

/// A scene as one GLB: each part a node with a mesh of its own, pictures as they came.
pub fn write(s: &Scene) -> Vec<u8> {
    write_with(s, None)
}

/// The same with what moves it: the bones as nodes before the parts', every movement key by key.
pub fn write_with(s: &Scene, moves: Option<&Bones>) -> Vec<u8> {
    write_noted(s, moves, &Value::Null)
}

/// ... and what Korat notes of it ([`note`]).
pub fn write_noted(s: &Scene, moves: Option<&Bones>, note: &Value) -> Vec<u8> {
    let mut bin: Vec<u8> = Vec::new();
    let (mut views, mut accessors) = (Vec::new(), Vec::new());
    let mut view = |bin: &mut Vec<u8>, bytes: &[u8], target: u32| -> usize {
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let mut v = json!({"buffer": 0, "byteOffset": bin.len(), "byteLength": bytes.len()});
        if target > 0 {
            v["target"] = json!(target);
        }
        bin.extend(bytes);
        views.push(v);
        views.len() - 1
    };
    fn bytes<const N: usize>(v: &[[f32; N]]) -> Vec<u8> {
        v.iter().flatten().flat_map(|x| x.to_le_bytes()).collect()
    }
    let (mut nodes, mut meshes) = (Vec::new(), Vec::new());
    let bones = moves.map_or(&[][..], |m| &m.bones);
    for (i, b) in bones.iter().enumerate() {
        let mut n = json!({"name": b.name, "translation": b.rest.0, "rotation": b.rest.1, "scale": b.rest.2});
        let under: Vec<usize> = (i + 1..bones.len()).filter(|k| bones[*k].up == Some(i)).collect();
        if !under.is_empty() {
            n["children"] = json!(under);
        }
        nodes.push(n);
    }
    for (k, p) in s.parts.iter().enumerate() {
        let hang = moves.and_then(|m| m.hangs.get(k)?.as_ref());
        let mut put = |bin: &mut Vec<u8>, data: &[u8], count: usize, ty: &str, more: Value| -> usize {
            let mut a = json!({"bufferView": view(bin, data, 34962), "componentType": 5126, "count": count, "type": ty});
            a.as_object_mut().unwrap().extend(more.as_object().cloned().unwrap_or_default());
            accessors.push(a);
            accessors.len() - 1
        };
        let b = Bounds::of(&p.pos);
        let mut at = Map::new();
        at.insert("POSITION".into(), json!(put(&mut bin, &bytes(&p.pos), p.pos.len(), "VEC3", json!({"min": b.lo, "max": b.hi}))));
        if !p.normals.is_empty() {
            at.insert("NORMAL".into(), json!(put(&mut bin, &bytes(&p.normals), p.pos.len(), "VEC3", Value::Null)));
        }
        if !p.uv.is_empty() {
            at.insert("TEXCOORD_0".into(), json!(put(&mut bin, &bytes(&p.uv), p.pos.len(), "VEC2", Value::Null)));
        }
        if !p.colors.is_empty() {
            at.insert("COLOR_0".into(), json!(put(&mut bin, &bytes(&p.colors), p.pos.len(), "VEC4", Value::Null)));
        }
        if let Some(h) = hang {
            // (four a set: as many sets as the vertex with the most needs, two at most, the strongest first)
            let mine = |i: usize| {
                let mut v = h.pulls[h.from[i] as usize..h.from[i + 1] as usize].to_vec();
                if v.len() > 8 {
                    v.sort_by(|a, b| b.1.total_cmp(&a.1));
                    v.truncate(8);
                }
                let sum: f32 = v.iter().map(|x| x.1).sum();
                if v.is_empty() || sum <= 0.0 {
                    return vec![(0, 1.0)];
                }
                if (sum - 1.0).abs() > 1e-4 {
                    v.iter_mut().for_each(|x| x.1 /= sum);
                }
                v
            };
            let all: Vec<Vec<(u32, f32)>> = (0..p.pos.len()).map(mine).collect();
            for set in 0..if all.iter().any(|v| v.len() > 4) { 2 } else { 1 } {
                let of = |v: &Vec<(u32, f32)>, c: usize| v.get(set * 4 + c).copied().unwrap_or((0, 0.0));
                let which: Vec<u8> = all.iter().flat_map(|v| (0..4).flat_map(|c| (of(v, c).0 as u16).to_le_bytes()).collect::<Vec<u8>>()).collect();
                let much: Vec<u8> = all.iter().flat_map(|v| (0..4).flat_map(|c| of(v, c).1.to_le_bytes()).collect::<Vec<u8>>()).collect();
                at.insert(format!("JOINTS_{set}"), json!(put(&mut bin, &which, p.pos.len(), "VEC4", json!({"componentType": 5123}))));
                at.insert(format!("WEIGHTS_{set}"), json!(put(&mut bin, &much, p.pos.len(), "VEC4", Value::Null)));
            }
        }
        let short = p.pos.len() < 65535;
        let ids: Vec<u8> = if short { p.tris.iter().flatten().flat_map(|i| (*i as u16).to_le_bytes()).collect() } else { p.tris.iter().flatten().flat_map(|i| i.to_le_bytes()).collect() };
        let ids = json!({"bufferView": view(&mut bin, &ids, 34963), "componentType": if short { 5123 } else { 5125 }, "count": p.tris.len() * 3, "type": "SCALAR"});
        accessors.push(ids);
        let mut prim = json!({"attributes": at, "indices": accessors.len() - 1, "mode": 4});
        if let Some(m) = p.material {
            prim["material"] = json!(m);
        }
        let mut node = json!({"name": p.name, "mesh": meshes.len()});
        if let Some(h) = hang {
            node["skin"] = json!(h.skin);
        }
        nodes.push(node);
        meshes.push(json!({"name": p.name, "primitives": [prim]}));
    }
    let mut skins = Vec::new();
    let mut animations = Vec::new();
    if let Some(m) = moves {
        let mut put = |bin: &mut Vec<u8>, data: Vec<u8>, count: usize, ty: &str, more: Value| -> usize {
            let mut a = json!({"bufferView": view(bin, &data, 0), "componentType": 5126, "count": count, "type": ty});
            a.as_object_mut().unwrap().extend(more.as_object().cloned().unwrap_or_default());
            accessors.push(a);
            accessors.len() - 1
        };
        for s in &m.skins {
            let back: Vec<u8> = s.iter().flat_map(|(_, m)| m.iter().flatten().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).collect();
            skins.push(json!({"inverseBindMatrices": put(&mut bin, back, s.len(), "MAT4", Value::Null), "joints": s.iter().map(|j| j.0).collect::<Vec<_>>()}));
        }
        for c in &m.clips {
            let (mut samplers, mut channels) = (Vec::new(), Vec::new());
            // (tracks keyed at the same moments share them)
            let mut known: Vec<(&[f32], usize)> = Vec::new();
            for t in &c.tracks {
                let input = match known.iter().find(|k| k.0 == t.times.as_slice()) {
                    Some(k) => k.1,
                    None => {
                        let i = put(&mut bin, t.times.iter().flat_map(|v| v.to_le_bytes()).collect(), t.times.len(), "SCALAR", json!({"min": [t.times[0]], "max": [t.end()]}));
                        known.push((&t.times, i));
                        i
                    }
                };
                let (wide, ty, path) = match t.what {
                    What::Move => (3, "VEC3", "translation"),
                    What::Turn => (4, "VEC4", "rotation"),
                    What::Size => (3, "VEC3", "scale"),
                };
                let values: Vec<u8> = t.values.iter().flat_map(|v| v[..wide].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).collect();
                let output = put(&mut bin, values, t.values.len(), ty, Value::Null);
                let way = match t.way {
                    Way::Step => "STEP",
                    Way::Linear => "LINEAR",
                    Way::Cubic => "CUBICSPLINE",
                };
                channels.push(json!({"sampler": samplers.len(), "target": {"node": t.bone, "path": path}}));
                samplers.push(json!({"input": input, "output": output, "interpolation": way}));
            }
            animations.push(json!({"name": c.name, "samplers": samplers, "channels": channels}));
        }
    }
    // (only the pictures some material uses, each once)
    let mut used: Vec<usize> = s.materials.iter().flat_map(|m| m.texs()).flatten().collect();
    used.sort_unstable();
    used.dedup();
    used.retain(|i| *i < s.images.len());
    let place = |i: Option<usize>| i.and_then(|i| used.iter().position(|u| *u == i));
    let mut kinds: Vec<&str> = Vec::new();
    let mut images = Vec::new();
    let mut textures = Vec::new();
    for (k, i) in used.iter().enumerate() {
        let t = &s.images[*i];
        let mime = t.kind().0;
        images.push(json!({"name": t.name, "mimeType": mime, "bufferView": view(&mut bin, &t.bytes, 0)}));
        textures.push(match mime {
            "image/webp" | "image/ktx2" => {
                let e = if mime == "image/webp" { "EXT_texture_webp" } else { "KHR_texture_basisu" };
                if !kinds.contains(&e) {
                    kinds.push(e);
                }
                json!({"sampler": 0, "extensions": {e: {"source": k}}})
            }
            _ => json!({"sampler": 0, "source": k}),
        });
    }
    let materials: Vec<Value> = s
        .materials
        .iter()
        .map(|m| {
            let mut p = json!({"baseColorFactor": m.base, "metallicFactor": m.metallic, "roughnessFactor": m.roughness});
            if let Some(i) = place(m.base_tex) {
                p["baseColorTexture"] = json!({"index": i});
            }
            if let Some(i) = place(m.metal_tex) {
                p["metallicRoughnessTexture"] = json!({"index": i});
            }
            let mut o = json!({"name": m.name, "pbrMetallicRoughness": p, "doubleSided": m.both_sides});
            for (key, t) in [("normalTexture", m.normal_tex), ("emissiveTexture", m.glow_tex), ("occlusionTexture", m.shade_tex)] {
                if let Some(i) = place(t) {
                    o[key] = json!({"index": i});
                }
            }
            let most = m.glow.iter().fold(0f32, |a, b| a.max(*b));
            if most > 1.0 {
                o["emissiveFactor"] = json!(mul(m.glow, 1.0 / most));
                o["extensions"] = json!({"KHR_materials_emissive_strength": {"emissiveStrength": most}});
            } else if most > 0.0 {
                o["emissiveFactor"] = json!(m.glow);
            }
            if let Some(was) = m.was {
                o["extras"] = json!({"koratColor": was});
            }
            match m.alpha {
                Alpha::Solid => {}
                Alpha::Cut(at) => (o["alphaMode"], o["alphaCutoff"]) = (json!("MASK"), json!(at)),
                Alpha::Blend => o["alphaMode"] = json!("BLEND"),
            }
            o
        })
        .collect();
    while bin.len() % 4 != 0 {
        bin.push(0);
    }
    let mut all = json!({
        "asset": if note.is_null() { json!({"version": "2.0", "generator": "Korat"}) } else { json!({"version": "2.0", "generator": "Korat", "extras": {"korat": note}}) },
        "scene": 0,
        "scenes": [{"nodes": (0..nodes.len()).filter(|i| bones.get(*i).is_none_or(|b| b.up.is_none())).collect::<Vec<_>>()}],
        "nodes": nodes, "meshes": meshes, "accessors": accessors, "bufferViews": views,
        "buffers": [{"byteLength": bin.len()}],
    });
    for (key, v) in [("materials", materials), ("images", images), ("textures", textures), ("skins", skins), ("animations", animations)] {
        if !v.is_empty() {
            all[key] = Value::Array(v);
        }
    }
    if !used.is_empty() {
        all["samplers"] = json!([{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}]);
    }
    let mut ext: Vec<&str> = Vec::new();
    if !kinds.is_empty() {
        all["extensionsRequired"] = json!(kinds);
        ext.append(&mut kinds);
    }
    if s.materials.iter().any(|m| m.glow.iter().any(|g| *g > 1.0)) {
        ext.push("KHR_materials_emissive_strength");
    }
    if !ext.is_empty() {
        all["extensionsUsed"] = json!(ext);
    }
    in_one(&all, &bin)
}

/// A GLB of its words and its bytes.
fn in_one(v: &Value, bin: &[u8]) -> Vec<u8> {
    let mut text = v.to_string().into_bytes();
    while text.len() % 4 != 0 {
        text.push(b' ');
    }
    let mut out = Vec::with_capacity(text.len() + bin.len() + 28);
    out.extend(b"glTF");
    for v in [2u32, (text.len() + bin.len() + 28) as u32, text.len() as u32] {
        out.extend(v.to_le_bytes());
    }
    out.extend(b"JSON");
    out.extend(text);
    out.extend((bin.len() as u32).to_le_bytes());
    out.extend(b"BIN\0");
    out.extend(bin);
    out
}

/// What Korat noted of a GLB it wrote ([`write_noted`]). Only its words are read.
pub fn note(path: &std::path::Path) -> Option<Value> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).ok()?;
    let mut head = [0u8; 20];
    f.read_exact(&mut head).ok()?;
    if &head[..4] != b"glTF" || &head[16..] != b"JSON" {
        return None;
    }
    let mut text = Vec::new();
    f.take(u32::from_le_bytes(head[12..16].try_into().ok()?).into()).read_to_end(&mut text).ok()?;
    let mut v: Value = serde_json::from_slice(&text).ok()?;
    Some(v["asset"]["extras"]["korat"].take()).filter(|n| !n.is_null())
}

/// What becomes of a material's texture, or its normal map.
pub enum Paint<'a> {
    With(&'a Tex),
    /// None, under this colour (a normal map: none).
    Colour([f32; 4]),
}

/// A GLB with other pictures on some of its materials (which one, whether it is its normal map), and everything else as it is: what Korat does not know
/// of too. (None: one that is not all in itself, or whose materials are told another way.)
pub fn repainted(b: &[u8], what: &[(usize, bool, Paint)]) -> Option<Vec<u8>> {
    let word = |at: usize| Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?) as usize);
    let long = word(12).filter(|_| b.starts_with(b"glTF") && b.get(16..20) == Some(b"JSON"))?;
    let mut v: Value = serde_json::from_slice(b.get(20..20 + long)?).ok()?;
    let bin = match b.get(20 + long + 4..20 + long + 8) {
        Some(b"BIN\0") => b.get(20 + long + 8..20 + long + 8 + word(20 + long)?)?,
        _ => return None,
    };
    let own = list(&v, "buffers").len() == 1 && v["buffers"][0]["uri"].is_null();
    let odd = v["extensionsUsed"].as_array().into_iter().flatten().any(|e| ["EXT_meshopt_compression", "KHR_meshopt_compression", "KHR_materials_pbrSpecularGlossiness"].iter().any(|x| e == x));
    if !own || odd {
        return None;
    }
    let mut views: Vec<Vec<u8>> = Vec::new();
    for x in list(&v, "bufferViews") {
        let (from, len) = (index(&x["byteOffset"]).unwrap_or(0), index(&x["byteLength"])?);
        views.push(bin.get(from..from.checked_add(len)?)?.to_vec());
    }
    let place = |m: usize, normal: bool| if normal { format!("/materials/{m}/normalTexture") } else { format!("/materials/{m}/pbrMetallicRoughness/baseColorTexture") };
    // (where a texture is used: every object there is that says `index` and is one)
    fn uses(v: &Value, t: usize) -> usize {
        match v {
            Value::Object(o) => o.iter().map(|(k, x)| usize::from(k.ends_with("Texture") && index(&x["index"]) == Some(t)) + uses(x, t)).sum(),
            Value::Array(l) => l.iter().map(|x| uses(x, t)).sum(),
            _ => 0,
        }
    }
    let source = |t: &Value| index(&t["source"]).or_else(|| ["EXT_texture_webp", "KHR_texture_basisu"].iter().find_map(|e| index(&t["extensions"][*e]["source"])));
    for (m, normal, paint) in what {
        let at = place(*m, *normal);
        v["materials"].get(*m)?;
        let had = v.pointer(&at).and_then(|t| index(&t["index"]));
        let (holder, key) = at.rsplit_once('/')?;
        match paint {
            Paint::Colour(c) => {
                if !normal && !v["materials"][*m]["pbrMetallicRoughness"].is_object() {
                    v["materials"][*m]["pbrMetallicRoughness"] = json!({});
                }
                if let Some(o) = v.pointer_mut(holder).and_then(Value::as_object_mut) {
                    o.remove(key);
                    if !normal {
                        o.insert("baseColorFactor".into(), json!(c));
                    }
                }
            }
            Paint::With(tex) => {
                // (in the old one's place, where nothing else shows that)
                let image = had.and_then(|t| source(&list(&v, "textures")[..].get(t)?.clone()).map(|i| (t, i)));
                let alone = image.filter(|(t, i)| uses(&v["materials"], *t) == 1 && list(&v, "textures").iter().filter(|x| source(x) == Some(*i)).count() == 1);
                let view = alone.and_then(|(_, i)| index(&v["images"][i]["bufferView"]));
                let view = match view {
                    Some(k) if k < views.len() => {
                        views[k] = tex.bytes.clone();
                        k
                    }
                    _ => {
                        if !v["bufferViews"].is_array() {
                            v["bufferViews"] = json!([]);
                        }
                        v["bufferViews"].as_array_mut()?.push(json!({"buffer": 0}));
                        views.push(tex.bytes.clone());
                        views.len() - 1
                    }
                };
                for key in ["images", "textures"] {
                    if !v[key].is_array() {
                        v[key] = json!([]);
                    }
                }
                let (mime, webp) = (tex.kind().0, tex.kind().1 == "webp");
                let picture = json!({"name": tex.name, "mimeType": mime, "bufferView": view});
                let i = match alone {
                    Some((_, i)) => {
                        v["images"][i] = picture;
                        i
                    }
                    None => {
                        v["images"].as_array_mut()?.push(picture);
                        list(&v, "images").len() - 1
                    }
                };
                let mut t = json!({});
                if let Some(sampler) = had.map(|t| v["textures"][t]["sampler"].clone()).filter(|s| !s.is_null()) {
                    t["sampler"] = sampler;
                }
                if webp {
                    t["extensions"] = json!({"EXT_texture_webp": {"source": i}});
                    for key in ["extensionsUsed", "extensionsRequired"] {
                        if !v[key].is_array() {
                            v[key] = json!([]);
                        }
                        if !v[key].as_array()?.contains(&json!("EXT_texture_webp")) {
                            v[key].as_array_mut()?.push(json!("EXT_texture_webp"));
                        }
                    }
                } else {
                    t["source"] = json!(i);
                }
                let t_at = match alone {
                    Some((k, _)) => {
                        v["textures"][k] = t;
                        k
                    }
                    None => {
                        v["textures"].as_array_mut()?.push(t);
                        list(&v, "textures").len() - 1
                    }
                };
                if had.is_some() {
                    v.pointer_mut(&at)?["index"] = json!(t_at);
                } else {
                    let m = &mut v["materials"][*m];
                    if *normal {
                        m["normalTexture"] = json!({"index": t_at});
                    } else {
                        if !m["pbrMetallicRoughness"].is_object() {
                            m["pbrMetallicRoughness"] = json!({});
                        }
                        m["pbrMetallicRoughness"]["baseColorTexture"] = json!({"index": t_at});
                        m["pbrMetallicRoughness"]["baseColorFactor"] = json!([1.0, 1.0, 1.0, 1.0]);
                    }
                }
            }
        }
    }
    let mut bin = Vec::new();
    for (x, bytes) in v["bufferViews"].as_array_mut()?.iter_mut().zip(&views) {
        while bin.len() % 8 != 0 {
            bin.push(0);
        }
        (x["byteOffset"], x["byteLength"]) = (json!(bin.len()), json!(bytes.len()));
        bin.extend(bytes);
    }
    while bin.len() % 4 != 0 {
        bin.push(0);
    }
    v["buffers"][0]["byteLength"] = json!(bin.len());
    Some(in_one(&v, &bin))
}
