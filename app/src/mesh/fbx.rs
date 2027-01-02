//! FBX, binary and as text: meshes with their materials and pictures (in it or beside it), bones and the first
//! movement. Turned and sized to a scene's way: metres, Y up. What it draws with curved patches is not read.

use std::collections::HashMap;
use std::sync::Arc;

use super::math::*;
use super::obj::{cut, linear};
use super::rig::{self, Held, Node as Joint, Rig, Skin};
use super::{Alpha, Material, Part, Tex};

const BAD: &str = "FBX 坏了";

#[derive(Debug, PartialEq)]
enum Value {
    Whole(i64),
    Real(f64),
    Text(Vec<u8>),
    Wholes(Vec<i64>),
    Reals(Vec<f64>),
}

#[derive(Debug, Default)]
struct Node {
    name: String,
    values: Vec<Value>,
    inner: Vec<Node>,
}

impl Node {
    fn get(&self, name: &str) -> Option<&Node> {
        self.inner.iter().find(|n| n.name == name)
    }
    fn all<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a Node> {
        self.inner.iter().filter(move |n| n.name == name)
    }
    fn whole(&self, i: usize) -> Option<i64> {
        match self.values.get(i)? {
            Value::Whole(v) => Some(*v),
            Value::Real(v) => Some(*v as i64),
            _ => None,
        }
    }
    fn real(&self, i: usize) -> Option<f64> {
        match self.values.get(i)? {
            Value::Whole(v) => Some(*v as f64),
            Value::Real(v) => Some(*v),
            _ => None,
        }
    }
    fn text(&self, i: usize) -> Option<String> {
        match self.values.get(i)? {
            Value::Text(v) => Some(String::from_utf8_lossy(v).into_owned()),
            _ => None,
        }
    }
    /// The numbers it is a list of.
    fn reals(&self) -> Vec<f64> {
        match self.values.first() {
            Some(Value::Reals(v)) => v.clone(),
            Some(Value::Wholes(v)) => v.iter().map(|v| *v as f64).collect(),
            _ => (0..self.values.len()).filter_map(|i| self.real(i)).collect(),
        }
    }
    fn wholes(&self) -> Vec<i64> {
        match self.values.first() {
            Some(Value::Wholes(v)) => v.clone(),
            Some(Value::Reals(v)) => v.iter().map(|v| *v as i64).collect(),
            _ => (0..self.values.len()).filter_map(|i| self.whole(i)).collect(),
        }
    }
    /// The numbers and texts of one of its properties (`Properties70`: name, type, label, flags, then those).
    fn prop(&self, name: &str) -> Option<&Node> {
        self.get("Properties70")?.inner.iter().find(|p| matches!(p.values.first(), Some(Value::Text(n)) if n == name.as_bytes()))
    }
    fn number(&self, name: &str) -> Option<f64> {
        self.prop(name)?.real(4)
    }
    fn three(&self, name: &str) -> Option<[f64; 3]> {
        let p = self.prop(name)?;
        Some([p.real(4)?, p.real(5)?, p.real(6)?])
    }
}

// ---------------------------------------------------------------- the file

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
    /// (from 7.5 on its lengths take eight bytes)
    long: bool,
    /// How much its packed lists may still become.
    room: usize,
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Option<&[u8]> {
        let v = self.b.get(self.at..self.at.checked_add(n)?)?;
        self.at += n;
        Some(v)
    }
    fn n32(&mut self) -> Option<usize> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?) as usize)
    }
    fn size(&mut self) -> Option<usize> {
        if self.long { usize::try_from(u64::from_le_bytes(self.take(8)?.try_into().ok()?)).ok() } else { self.n32() }
    }

    /// The next node (`Ok(None)`: the end of a list of them).
    fn node(&mut self, depth: usize, most: usize) -> Option<Option<Node>> {
        let (end, count, _) = (self.size()?, self.size()?, self.size()?);
        let name = self.take(1)?[0] as usize;
        if end == 0 {
            return Some(None);
        }
        if end > most || end < self.at || depth > 64 {
            return None;
        }
        let mut n = Node { name: String::from_utf8_lossy(self.take(name)?).into_owned(), ..Node::default() };
        for _ in 0..count {
            let v = self.value()?;
            n.values.push(v);
        }
        while self.at < end {
            match self.node(depth + 1, end)? {
                Some(c) => n.inner.push(c),
                None => break,
            }
        }
        self.at = end;
        Some(Some(n))
    }

    fn value(&mut self) -> Option<Value> {
        let kind = self.take(1)?[0];
        Some(match kind {
            b'C' | b'B' => Value::Whole(i64::from(self.take(1)?[0])),
            b'Y' => Value::Whole(i64::from(i16::from_le_bytes(self.take(2)?.try_into().ok()?))),
            b'I' => Value::Whole(i64::from(i32::from_le_bytes(self.take(4)?.try_into().ok()?))),
            b'L' => Value::Whole(i64::from_le_bytes(self.take(8)?.try_into().ok()?)),
            b'F' => Value::Real(f64::from(f32::from_le_bytes(self.take(4)?.try_into().ok()?))),
            b'D' => Value::Real(f64::from_le_bytes(self.take(8)?.try_into().ok()?)),
            b'S' | b'R' => {
                let n = self.n32()?;
                Value::Text(self.take(n)?.to_vec())
            }
            b'f' | b'd' | b'l' | b'i' | b'b' | b'c' => {
                let (count, packed, size) = (self.n32()?, self.n32()?, self.n32()?);
                let each = match kind {
                    b'd' | b'l' => 8,
                    b'f' | b'i' => 4,
                    _ => 1,
                };
                let whole = count.checked_mul(each)?;
                self.room = self.room.checked_sub(whole)?;
                let raw = self.take(if packed == 1 { size } else { whole })?;
                let held;
                let raw = if packed == 1 {
                    use std::io::Read;
                    let mut out = Vec::new();
                    flate2::read::ZlibDecoder::new(raw).take(whole as u64).read_to_end(&mut out).ok()?;
                    held = out;
                    held.get(..whole)?
                } else {
                    raw
                };
                match kind {
                    b'f' => Value::Reals(raw.chunks_exact(4).map(|c| f64::from(f32::from_le_bytes([c[0], c[1], c[2], c[3]]))).collect()),
                    b'd' => Value::Reals(raw.chunks_exact(8).map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])).collect()),
                    b'i' => Value::Wholes(raw.chunks_exact(4).map(|c| i64::from(i32::from_le_bytes([c[0], c[1], c[2], c[3]]))).collect()),
                    b'l' => Value::Wholes(raw.chunks_exact(8).map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])).collect()),
                    _ => Value::Wholes(raw.iter().map(|c| i64::from(*c)).collect()),
                }
            }
            _ => return None,
        })
    }
}

/// The same written as text: `Name: value, value { … }`, a list as `*3 { a: 1,2,3 }`.
fn written(b: &[u8]) -> Option<Node> {
    let mut at = 0;
    let mut open = vec![Node::default()];
    let number = |w: &str| w.parse::<i64>().map(Value::Whole).or_else(|_| w.parse::<f64>().map(Value::Real)).ok();
    while at < b.len() {
        match b[at] {
            b';' => at += b[at..].iter().position(|c| *c == b'\n').unwrap_or(b.len() - at),
            c if c.is_ascii_whitespace() => at += 1,
            b',' => at += 1,
            b'{' => {
                at += 1;
                let n = open.last_mut()?.inner.pop()?;
                open.push(n);
                if open.len() > 64 {
                    return None;
                }
            }
            b'}' => {
                at += 1;
                let mut n = open.pop()?;
                // (`*3 { a: … }`: its list is its value)
                if let Some(a) = n.inner.iter().position(|c| c.name == "a") {
                    let a = n.inner.swap_remove(a);
                    let whole = a.values.iter().all(|v| matches!(v, Value::Whole(_)));
                    n.values = vec![if whole { Value::Wholes(a.wholes()) } else { Value::Reals(a.reals()) }];
                }
                open.last_mut()?.inner.push(n);
            }
            b'"' => {
                let end = at + 1 + b[at + 1..].iter().position(|c| *c == b'"')?;
                open.last_mut()?.inner.last_mut()?.values.push(Value::Text(b[at + 1..end].to_vec()));
                at = end + 1;
            }
            _ => {
                let end = at + b[at..].iter().position(|c| c.is_ascii_whitespace() || b",:{}\"".contains(c)).unwrap_or(b.len() - at);
                if end == at {
                    // (a colon by itself)
                    at += 1;
                    continue;
                }
                let w = std::str::from_utf8(&b[at..end]).ok()?;
                at = end;
                if b.get(at) == Some(&b':') {
                    at += 1;
                    open.last_mut()?.inner.push(Node { name: w.to_owned(), ..Node::default() });
                } else if !w.starts_with('*') {
                    let v = number(w).unwrap_or_else(|| Value::Text(w.as_bytes().to_vec()));
                    open.last_mut()?.inner.last_mut()?.values.push(v);
                }
            }
        }
    }
    (open.len() == 1).then(|| open.pop()).flatten()
}

fn read(b: &[u8]) -> Result<Node, String> {
    if !b.starts_with(b"Kaydara FBX Binary") {
        return written(b).filter(|n| n.get("Objects").is_some()).ok_or_else(|| BAD.into());
    }
    let version = b.get(23..27).map(|v| u32::from_le_bytes([v[0], v[1], v[2], v[3]])).ok_or(BAD)?;
    if version < 7000 {
        return Err(format!("FBX 是第 {}.{} 版的，太旧了：要 7 以后的", version / 1000, version / 100 % 10));
    }
    let mut r = Reader { b, at: 27, long: version >= 7500, room: b.len().saturating_mul(1100).min(1 << 31) };
    let mut top = Node::default();
    while r.at < b.len() {
        match r.node(0, b.len()).ok_or(BAD)? {
            Some(n) => top.inner.push(n),
            None => break,
        }
    }
    Ok(top)
}

// ---------------------------------------------------------------- what is in it

type Id = i64;

/// Things by their number, what each is joined to and from, with the property it is joined at.
struct File<'a> {
    of: HashMap<Id, &'a Node>,
    from: HashMap<Id, Vec<(Id, String)>>,
}

impl<'a> File<'a> {
    /// What is joined into a thing, of a kind.
    fn joined(&self, id: Id, kind: &'a str) -> impl Iterator<Item = (Id, &'a Node, &str)> {
        self.from.get(&id).into_iter().flatten().filter_map(move |(c, at)| Some((*c, *self.of.get(c)?, at.as_str()))).filter(move |(_, n, _)| n.name == kind)
    }
}

/// `Name\0\1Model`, or `Model::Name` as text: the name.
fn named(n: &Node) -> String {
    let t = n.text(1).unwrap_or_default();
    let t = t.split('\0').next().unwrap_or_default();
    t.rsplit_once("::").map_or(t, |(_, n)| n).to_owned()
}

fn v3(v: [f64; 3]) -> V3 {
    v.map(|v| v as f32)
}

/// Turns about the three axes in the order a node says (0: about X first).
fn euler(v: V3, order: i64) -> M4 {
    let [x, y, z] = [0, 1, 2].map(|i| about(i, v[i]));
    let (a, b, c) = match order {
        1 => (x, z, y),
        2 => (y, z, x),
        3 => (y, x, z),
        4 => (z, x, y),
        5 => (z, y, x),
        _ => (x, y, z),
    };
    times(&c, &times(&b, &a))
}

fn matrix(v: &[f64]) -> Option<M4> {
    (v.len() >= 16).then(|| std::array::from_fn(|c| std::array::from_fn(|r| v[c * 4 + r] as f32)))
}

/// What turns a turn back.
fn back(m: &M4) -> M4 {
    let mut out = ONE;
    (0..3).for_each(|c| (0..3).for_each(|r| out[c][r] = m[r][c]));
    out
}

/// What of a node's place does not change while it moves.
struct Stand {
    t: V3,
    r: V3,
    s: V3,
    order: i64,
    before: M4,
    after: M4,
    turn_off: V3,
    turn_pivot: V3,
    size_off: V3,
    size_pivot: V3,
}

impl Stand {
    fn of(n: &Node) -> Stand {
        let get = |k: &str| n.three(k).map_or([0.0; 3], v3);
        let used = n.number("RotationActive").is_none_or(|v| v != 0.0);
        Stand {
            t: get("Lcl Translation"),
            r: get("Lcl Rotation"),
            s: n.three("Lcl Scaling").map_or([1.0; 3], v3),
            order: if used { n.number("RotationOrder").unwrap_or(0.0) as i64 } else { 0 },
            before: if used { euler(get("PreRotation"), 0) } else { ONE },
            after: if used { back(&euler(get("PostRotation"), 0)) } else { ONE },
            turn_off: get("RotationOffset"),
            turn_pivot: get("RotationPivot"),
            size_off: get("ScalingOffset"),
            size_pivot: get("ScalingPivot"),
        }
    }
    fn at(&self, t: V3, r: V3, s: V3) -> M4 {
        let m = moved(add(add(t, self.turn_off), self.turn_pivot));
        let m = times(&m, &times(&self.before, &times(&euler(r, self.order), &self.after)));
        let m = times(&m, &moved(add(sub(self.size_off, self.turn_pivot), self.size_pivot)));
        times(&m, &times(&scaled(s), &moved(mul(self.size_pivot, -1.0))))
    }
}

/// A list a corner looks its value up in: by corner, vertex or face, straight or through numbers.
struct Layer<const N: usize> {
    values: Vec<f64>,
    ids: Vec<i64>,
    by: u8,
}

impl<const N: usize> Layer<N> {
    fn of(n: &Node, values: &str, ids: &str) -> Option<Layer<N>> {
        let by = match n.get("MappingInformationType")?.text(0)?.as_str() {
            "ByPolygonVertex" => 0,
            "ByVertice" | "ByVertex" => 1,
            "ByPolygon" => 2,
            "AllSame" => 3,
            _ => return None,
        };
        let direct = n.get("ReferenceInformationType").and_then(|r| r.text(0)).is_none_or(|r| r == "Direct");
        Some(Layer { values: n.get(values)?.reals(), ids: if direct { Vec::new() } else { n.get(ids).map(Node::wholes).unwrap_or_default() }, by })
    }
    fn get(&self, corner: usize, vertex: usize, face: usize) -> Option<[f32; N]> {
        let i = [corner, vertex, face, 0][self.by as usize];
        let i = if self.ids.is_empty() { i } else { usize::try_from(*self.ids.get(i)?).ok()? };
        let v = self.values.get(i.checked_mul(N)?..i.checked_mul(N)?.checked_add(N)?)?;
        Some(std::array::from_fn(|k| v[k] as f32))
    }
}

/// A mesh's corners as vertices, apart by material, with the point each came from.
fn mesh(g: &Node, colors: bool) -> Option<Vec<(usize, Part, Vec<u32>)>> {
    let places = g.get("Vertices")?.reals();
    let count = places.len() / 3;
    let ids = g.get("PolygonVertexIndex")?.wholes();
    let normals = g.get("LayerElementNormal").and_then(|l| Layer::<3>::of(l, "Normals", "NormalsIndex"));
    let uvs = g.get("LayerElementUV").and_then(|l| Layer::<2>::of(l, "UV", "UVIndex"));
    let tints = g.get("LayerElementColor").filter(|_| colors).and_then(|l| Layer::<4>::of(l, "Colors", "ColorIndex"));
    let kinds = g.get("LayerElementMaterial").and_then(|l| Some((l.get("MappingInformationType")?.text(0)? == "ByPolygon", l.get("Materials")?.wholes())));
    let mut parts: Vec<(usize, Part, Vec<u32>)> = Vec::new();
    let mut seen: Vec<HashMap<[u32; 10], u32>> = Vec::new();
    let mut face: Vec<(usize, usize)> = Vec::new();
    let mut faces = 0;
    for (corner, id) in ids.iter().enumerate() {
        // (the last of a face is told by being below nothing)
        let (v, ends) = if *id < 0 { (!*id, true) } else { (*id, false) };
        face.push((corner, usize::try_from(v).ok().filter(|v| *v < count)?));
        if !ends {
            continue;
        }
        let material = match &kinds {
            Some((true, of)) => of.get(faces).copied().unwrap_or(0).max(0) as usize,
            Some((false, of)) => of.first().copied().unwrap_or(0).max(0) as usize,
            None => 0,
        };
        let k = parts.iter().position(|p| p.0 == material).unwrap_or_else(|| {
            parts.push((material, Part::default(), Vec::new()));
            seen.push(HashMap::new());
            parts.len() - 1
        });
        let (_, part, from) = &mut parts[k];
        let made: Vec<u32> = face
            .iter()
            .map(|(c, v)| {
                let n = normals.as_ref().map(|l| l.get(*c, *v, faces).unwrap_or([0.0, 1.0, 0.0]));
                let uv = uvs.as_ref().map(|l| l.get(*c, *v, faces).unwrap_or([0.0; 2]));
                let t = tints.as_ref().map(|l| l.get(*c, *v, faces).unwrap_or([1.0; 4]));
                let (a, b, d) = (n.unwrap_or_default(), uv.unwrap_or_default(), t.unwrap_or_default());
                let key = [*v as u32, a[0].to_bits(), a[1].to_bits(), a[2].to_bits(), b[0].to_bits(), b[1].to_bits(), d[0].to_bits(), d[1].to_bits(), d[2].to_bits(), d[3].to_bits()];
                *seen[k].entry(key).or_insert_with(|| {
                    part.pos.push([0, 1, 2].map(|i| places[v * 3 + i] as f32));
                    part.normals.extend(n);
                    part.uv.extend(uv.map(|uv| [uv[0], 1.0 - uv[1]]));
                    part.colors.extend(t.map(|t| [linear(t[0]), linear(t[1]), linear(t[2]), t[3]]));
                    from.push(*v as u32);
                    from.len() as u32 - 1
                })
            })
            .collect();
        if made.len() >= 3 {
            cut(&made, &part.pos, &mut part.tris);
        }
        face.clear();
        faces += 1;
    }
    Some(parts)
}

pub fn rig(b: &[u8], beside: &dyn Fn(&str) -> Option<Vec<u8>>, moving: bool) -> Result<Rig, String> {
    let top = read(b)?;
    let objects = top.get("Objects").ok_or(BAD)?;
    let mut f = File { of: HashMap::new(), from: HashMap::new() };
    f.of.extend(objects.inner.iter().filter_map(|n| Some((n.whole(0)?, n))));
    let mut up: HashMap<Id, Id> = HashMap::new();
    for c in top.get("Connections").into_iter().flat_map(|c| &c.inner) {
        let (Some(child), Some(to)) = (c.whole(1), c.whole(2)) else { continue };
        f.from.entry(to).or_default().push((child, c.text(3).unwrap_or_default()));
        if [child, to].iter().all(|i| f.of.get(i).is_some_and(|n| n.name == "Model")) {
            up.insert(child, to);
        }
    }
    let mut out = Rig::default();
    // (the file's own way up and size, as a node over all: it says how many centimetres a unit is)
    let said = |k: &str| top.get("GlobalSettings").and_then(|g| g.number(k));
    let mut world = [[0.0f32; 4]; 4];
    for (to, k, d) in [(1, "Up", 1.0), (2, "Front", 2.0), (0, "Coord", 0.0)] {
        let axis = said(&format!("{k}Axis")).unwrap_or(d).clamp(0.0, 2.0) as usize;
        world[axis][to] = if said(&format!("{k}AxisSign")).unwrap_or(1.0) < 0.0 { -1.0 } else { 1.0 };
    }
    world[3][3] = 1.0;
    let turns = (det(&world) - 1.0).abs() < 1e-3;
    let size = said("UnitScaleFactor").filter(|s| s.is_finite() && *s > 0.0).unwrap_or(1.0) as f32 / 100.0;
    out.nodes.push(Joint { rest: times(&scaled([size; 3]), if turns { &world } else { &ONE }), there: true, ..Joint::default() });
    let models: Vec<&Node> = objects.all("Model").filter(|m| m.whole(0).is_some()).collect();
    let at: HashMap<Id, usize> = models.iter().enumerate().filter_map(|(i, m)| Some((m.whole(0)?, i + 1))).collect();
    let stands: Vec<Stand> = models.iter().map(|m| Stand::of(m)).collect();
    for (m, s) in models.iter().zip(&stands) {
        let over = m.whole(0).and_then(|i| up.get(&i)).and_then(|u| at.get(u)).copied().unwrap_or(0);
        out.nodes.push(Joint { name: named(m), up: Some(over), rest: s.at(s.t, s.r, s.s), there: true, ..Joint::default() });
    }
    let mut looks = Looks { f: &f, beside, pictures: HashMap::new(), materials: HashMap::new() };
    for (i, m) in models.iter().enumerate() {
        let id = m.whole(0).unwrap_or_default();
        let used: Vec<usize> = f.joined(id, "Material").map(|(id, n, _)| looks.material(id, n, &mut out)).collect();
        // (what moves the mesh and not what hangs from the node)
        let own = {
            let get = |k: &str| m.three(k).map_or([0.0; 3], v3);
            times(&moved(get("GeometricTranslation")), &times(&euler(get("GeometricRotation"), 0), &scaled(m.three("GeometricScaling").map_or([1.0; 3], v3))))
        };
        for (geometry, g, _) in f.joined(id, "Geometry") {
            let Some(parts) = mesh(g, true) else { continue };
            let pulls = skin(&f, geometry, g, &at, &own, &mut out.skins);
            for (material, mut part, from) in parts {
                part.name = named(m);
                part.material = used.get(material).copied().or(used.first().copied());
                let mut held = Held { part, node: i + 1, skin: None, from: Vec::new(), pulls: Vec::new() };
                if let Some((skin, of)) = &pulls {
                    held.skin = Some(*skin);
                    for v in &from {
                        held.from.push(held.pulls.len() as u32);
                        held.pulls.extend(of.get(*v as usize).into_iter().flatten());
                    }
                    held.from.push(held.pulls.len() as u32);
                } else {
                    super::ops::place(&mut held.part, &own);
                }
                out.held.push(held);
            }
        }
    }
    out.moves = objects.all("AnimationStack").count();
    if moving {
        moves(&f, objects, &at, &stands, &mut out);
    }
    Ok(out)
}

type Pulls = Vec<Vec<(u32, f32)>>;

/// Which bones pull at each point of a mesh.
fn skin(f: &File, geometry: Id, g: &Node, at: &HashMap<Id, usize>, own: &M4, skins: &mut Vec<Skin>) -> Option<(usize, Pulls)> {
    let count = g.get("Vertices")?.values.first().map(|v| if let Value::Reals(v) = v { v.len() / 3 } else { 0 })?;
    let mut pulls: Pulls = vec![Vec::new(); count];
    let mut skin = Skin::default();
    for (id, _, _) in f.joined(geometry, "Deformer") {
        for (cluster, c, _) in f.joined(id, "Deformer") {
            let Some(bone) = f.joined(cluster, "Model").find_map(|(id, ..)| at.get(&id)) else { continue };
            let (Some(ids), Some(weights)) = (c.get("Indexes"), c.get("Weights")) else { continue };
            let Some(into) = c.get("Transform").and_then(|t| matrix(&t.reals())) else { continue };
            let k = skin.joints.len() as u32;
            skin.joints.push((*bone, times(&into, own)));
            for (i, w) in ids.wholes().into_iter().zip(weights.reals()) {
                if let Some(p) = usize::try_from(i).ok().and_then(|i| pulls.get_mut(i)) {
                    p.push((k, w as f32));
                }
            }
        }
    }
    if skin.joints.is_empty() {
        return None;
    }
    skins.push(skin);
    Some((skins.len() - 1, pulls))
}

/// Seconds: how many of its ticks.
const TICKS: f64 = 46_186_158_000.0;

/// Where the first movement has each node, moment by moment.
fn moves(f: &File, objects: &Node, at: &HashMap<Id, usize>, stands: &[Stand], out: &mut Rig) {
    // (the one with the most in it: exporters leave empty ones beside)
    let layers: Vec<Id> = objects.all("AnimationStack").filter_map(|s| s.whole(0)).flat_map(|s| f.joined(s, "AnimationLayer").map(|l| l.0).collect::<Vec<_>>()).collect();
    let layers = if layers.is_empty() { objects.all("AnimationLayer").filter_map(|l| l.whole(0)).collect() } else { layers };
    let Some(layer) = layers.into_iter().rev().max_by_key(|l| f.joined(*l, "AnimationCurveNode").count()) else { return };
    let own: std::collections::HashSet<Id> = f.joined(layer, "AnimationCurveNode").map(|n| n.0).collect();
    type Curve = (Vec<i64>, Vec<f64>);
    // (for a node: its three properties, three numbers each, and what each is without a curve)
    let mut tracks: Vec<(usize, [([Option<Curve>; 3], [Option<f64>; 3]); 3])> = Vec::new();
    let (mut first, mut last) = (i64::MAX, i64::MIN);
    for (id, i) in at {
        let mut t: [([Option<Curve>; 3], [Option<f64>; 3]); 3] = Default::default();
        let mut any = false;
        for (node, n, prop) in f.joined(*id, "AnimationCurveNode").filter(|n| own.contains(&n.0)) {
            let which = match prop {
                "Lcl Translation" => 0,
                "Lcl Rotation" => 1,
                "Lcl Scaling" => 2,
                _ => continue,
            };
            for (k, name) in ["d|X", "d|Y", "d|Z"].into_iter().enumerate() {
                t[which].1[k] = n.number(name);
                let Some((_, c, _)) = f.joined(node, "AnimationCurve").find(|c| c.2 == name) else { continue };
                let (Some(times), Some(values)) = (c.get("KeyTime"), c.get("KeyValueFloat")) else { continue };
                let (times, values) = (times.wholes(), values.reals());
                if times.is_empty() || times.len() != values.len() {
                    continue;
                }
                (first, last) = (first.min(times[0]), last.max(times[times.len() - 1]));
                t[which].0[k] = Some((times, values));
                any = true;
            }
        }
        if any {
            tracks.push((*i, t));
        }
    }
    if first >= last {
        return;
    }
    let count = rig::moments(last.saturating_sub(first) as f64 / TICKS, tracks.len());
    for (node, tracks) in tracks {
        let s = &stands[node - 1];
        let rest = [s.t, s.r, s.s];
        out.nodes[node].frames = (0..count)
            .map(|k| {
                let t = first.saturating_add((k as f64 / rig::RATE * TICKS) as i64);
                let [a, b, c] = std::array::from_fn(|p| {
                    std::array::from_fn(|i| {
                        let Some((times, values)) = &tracks[p].0[i] else { return tracks[p].1[i].map_or(rest[p][i], |v| v as f32) };
                        let next = times.partition_point(|x| *x <= t);
                        if next == 0 || next == times.len() {
                            return values[next.saturating_sub(1)] as f32;
                        }
                        let far = (t - times[next - 1]) as f64 / (times[next].saturating_sub(times[next - 1])).max(1) as f64;
                        (values[next - 1] + (values[next] - values[next - 1]) * far) as f32
                    })
                });
                s.at(a, b, c)
            })
            .collect();
    }
}

/// Materials and pictures, each read once.
struct Looks<'a> {
    f: &'a File<'a>,
    beside: &'a dyn Fn(&str) -> Option<Vec<u8>>,
    pictures: HashMap<Id, Option<usize>>,
    materials: HashMap<Id, usize>,
}

impl Looks<'_> {
    fn material(&mut self, id: Id, n: &Node, out: &mut Rig) -> usize {
        if let Some(m) = self.materials.get(&id) {
            return *m;
        }
        let color = |k: &str, by: &str| n.three(k).map(|c| c.map(|c| linear(c as f32) * n.number(by).unwrap_or(1.0) as f32));
        let mut m = Material { name: named(n), ..Material::default() };
        if let Some(c) = color("DiffuseColor", "DiffuseFactor").or_else(|| n.three("Maya|base_color").map(|c| c.map(|c| c as f32))) {
            (m.base[0], m.base[1], m.base[2]) = (c[0], c[1], c[2]);
        }
        m.glow = color("EmissiveColor", "EmissiveFactor").unwrap_or([0.0; 3]);
        // (how solid it is: told in two ways, the second as how see-through, and by some wrongly as 1 for a solid one)
        let solid = n.number("Opacity").or_else(|| n.number("TransparencyFactor").map(|t| 1.0 - t)).unwrap_or(1.0) as f32;
        if solid > 0.0 && solid < 1.0 {
            (m.base[3], m.alpha) = (solid, Alpha::Blend);
        }
        if let Some(s) = n.number("Shininess").or(n.number("ShininessExponent")) {
            m.roughness = (1.0 - (s.max(0.0) as f32 / 100.0).sqrt()).clamp(0.1, 1.0);
        }
        m.metallic = n.number("Maya|metallic").unwrap_or(0.0) as f32;
        let used: Vec<(Id, String)> = self.f.joined(id, "Texture").map(|(id, _, at)| (id, at.to_owned())).chain(self.f.joined(id, "LayeredTexture").filter_map(|(l, _, at)| Some((self.f.joined(l, "Texture").next()?.0, at.to_owned())))).collect();
        for (tex, at) in used {
            let slot = match at.as_str() {
                "DiffuseColor" | "Diffuse" | "Maya|baseColor" | "Maya|TEX_color_map" | "3dsMax|Parameters|base_color_map" | "3dsMax|main|baseColorMap" => 0,
                "NormalMap" | "Maya|normalCamera" | "Maya|TEX_normal_map" | "3dsMax|Parameters|bump_map" | "3dsMax|main|norm_map" => 1,
                "EmissiveColor" | "Maya|emissionColor" | "Maya|TEX_emissive_map" | "3dsMax|Parameters|emission_map" => 2,
                "TransparentColor" | "TransparencyFactor" => 3,
                _ => continue,
            };
            let Some(t) = self.picture(tex, out) else { continue };
            match slot {
                0 => {
                    m.base_tex = Some(t);
                    // (its colour does not count where a picture has it, and is black with some)
                    (m.base[0], m.base[1], m.base[2]) = (1.0, 1.0, 1.0);
                }
                1 => m.normal_tex = Some(t),
                2 => {
                    m.glow_tex = Some(t);
                    m.glow = [1.0; 3];
                }
                // (cut out by the alpha of the picture it is coloured with)
                _ => m.alpha = Alpha::Cut(0.5),
            }
        }
        out.materials.push(m);
        self.materials.insert(id, out.materials.len() - 1);
        out.materials.len() - 1
    }

    /// A picture: held in the file, or beside it.
    fn picture(&mut self, id: Id, out: &mut Rig) -> Option<usize> {
        if let Some(p) = self.pictures.get(&id) {
            return *p;
        }
        let t = self.f.of.get(&id)?;
        let name = |n: &Node| ["RelativeFilename", "FileName", "Filename"].iter().find_map(|k| n.get(k)?.text(0)).filter(|n| !n.is_empty());
        let videos: Vec<&Node> = self.f.joined(id, "Video").map(|v| v.1).collect();
        // (held once, by one of several that name it)
        let file = |n: &str| n.rsplit(['/', '\\']).next().unwrap_or_default().to_lowercase();
        let names: Vec<String> = name(t).into_iter().chain(videos.iter().filter_map(|v| name(v))).collect();
        let held = |v: &&Node| match v.get("Content")?.values.first()? {
            Value::Text(b) if b.len() > 16 => Some(b.clone()),
            _ => None,
        };
        let same = || self.f.of.values().filter(|v| v.name == "Video" && name(v).is_some_and(|n| names.iter().any(|m| file(m) == file(&n)))).find_map(|v| held(&v));
        let bytes = videos.iter().find_map(held).or_else(same).or_else(|| names.iter().find_map(|n| (self.beside)(n)));
        let made = bytes.map(|b| {
            let called = names.first().map(|n| n.rsplit(['/', '\\']).next().unwrap_or_default().rsplit_once('.').map_or(n.as_str(), |(s, _)| s).to_owned()).unwrap_or_default();
            out.images.push(Arc::new(Tex::of(&called, b)));
            out.images.len() - 1
        });
        self.pictures.insert(id, made);
        made
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// A file written as text, as the binary kind.
    pub fn packed(text: &[u8]) -> Vec<u8> {
        fn put(n: &Node, out: &mut Vec<u8>) {
            let from = out.len();
            out.extend([0; 12]);
            out.push(n.name.len() as u8);
            out.extend(n.name.as_bytes());
            let start = out.len();
            for v in &n.values {
                match v {
                    Value::Whole(v) => {
                        out.push(b'L');
                        out.extend(v.to_le_bytes());
                    }
                    Value::Real(v) => {
                        out.push(b'D');
                        out.extend(v.to_le_bytes());
                    }
                    Value::Text(v) => {
                        out.push(b'S');
                        out.extend((v.len() as u32).to_le_bytes());
                        out.extend(v);
                    }
                    Value::Wholes(_) | Value::Reals(_) => {
                        let (kind, raw): (u8, Vec<u8>) = match v {
                            Value::Wholes(v) => (b'l', v.iter().flat_map(|v| v.to_le_bytes()).collect()),
                            Value::Reals(v) => (b'd', v.iter().flat_map(|v| v.to_le_bytes()).collect()),
                            _ => unreachable!(),
                        };
                        let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
                        std::io::Write::write_all(&mut z, &raw).unwrap();
                        let z = z.finish().unwrap();
                        out.push(kind);
                        for n in [raw.len() / 8, 1, z.len()] {
                            out.extend((n as u32).to_le_bytes());
                        }
                        out.extend(z);
                    }
                }
            }
            let list = out.len() - start;
            if !n.inner.is_empty() {
                n.inner.iter().for_each(|n| put(n, out));
                out.extend([0; 13]);
            }
            let end = out.len();
            for (i, v) in [end, n.values.len(), list].into_iter().enumerate() {
                out[from + i * 4..from + i * 4 + 4].copy_from_slice(&(v as u32).to_le_bytes());
            }
        }
        let mut out = b"Kaydara FBX Binary  \0\x1a\0".to_vec();
        out.extend(7400u32.to_le_bytes());
        written(text).unwrap().inner.iter().for_each(|n| put(n, &mut out));
        out.extend([0; 13]);
        out
    }
}
