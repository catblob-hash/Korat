//! USD: `.usdz` (a ZIP), as text (`.usda`) and packed (`.usdc`): meshes in their places, the plain materials all of them
//! have (UsdPreviewSurface) and their pictures, what a layer takes from the others beside it. As it stands: bones and
//! movements are not read.

use std::collections::HashMap;
use std::sync::Arc;

use super::math::*;
use super::obj::cut;
use super::rig::{Held, Node, Rig};
use super::{Alpha, Material, Part, Scene, Tex, pose, zip};

const BAD: &str = "USD 坏了";
/// How many numbers one list may have.
const MOST: usize = 1 << 28;

/// A property's value: numbers of any kind in a row, or words (tokens, texts, files, paths).
#[derive(Clone, Debug, Default, PartialEq)]
struct Kept {
    numbers: Vec<f64>,
    words: Vec<String>,
}

#[derive(Debug, Default)]
struct Prop {
    value: Kept,
    /// Paths it takes its value from, or stands for.
    to: Vec<String>,
    /// How its values lie on a mesh (`vertex`, `faceVarying` …).
    lies: String,
}

#[derive(Debug, Default)]
struct Prim {
    kind: String,
    path: String,
    props: HashMap<String, Prop>,
    /// What it takes from another file, and which prim of it.
    from: Option<(String, String)>,
    /// Whether it is there, not only described.
    there: bool,
}

/// A layer: its prims in order, and what is said of all of it.
#[derive(Debug, Default)]
struct Layer {
    prims: Vec<Prim>,
    up_z: bool,
    size: Option<f64>,
    main: String,
}

type Beside<'a> = &'a dyn Fn(&str) -> Option<Vec<u8>>;

pub fn read(b: &[u8], beside: Beside) -> Result<Scene, String> {
    let mut out = Rig::default();
    if b.starts_with(b"PK") {
        let files = zip::read(b)?;
        // (its first file is the one)
        let (name, main) = files.iter().find(|(n, _)| [".usdc", ".usda", ".usd"].iter().any(|e| n.to_ascii_lowercase().ends_with(e))).ok_or("USDZ 里没有 USD")?;
        let dir = name.rsplit_once('/').map_or("", |(d, _)| d);
        let get = |n: &str| {
            let n = tidy(dir, n);
            files.iter().find(|(f, _)| *f == n).or_else(|| files.iter().find(|(f, _)| f.rsplit('/').next() == n.rsplit('/').next())).map(|(_, b)| b.clone())
        };
        build(main, &get, &mut out, 0, None)?;
    } else {
        build(b, beside, &mut out, 0, None)?;
    }
    Ok(out.scene(None))
}

/// A name from a folder of the archive's, without its `./` and `../`.
fn tidy(dir: &str, name: &str) -> String {
    let mut at: Vec<&str> = if name.starts_with('/') { Vec::new() } else { dir.split('/').filter(|p| !p.is_empty()).collect() };
    for p in name.split('/') {
        match p {
            "" | "." => {}
            ".." => drop(at.pop()),
            p => at.push(p),
        }
    }
    at.join("/")
}

fn layer(b: &[u8]) -> Result<Layer, String> {
    if b.starts_with(b"PXR-USDC") { packed(b).ok_or_else(|| BAD.into()) } else { written(&String::from_utf8_lossy(b)) }
}

// ---------------------------------------------------------------- the scene

fn parent(path: &str) -> &str {
    path.rsplit_once('/').map_or("", |(p, _)| p)
}

impl Prim {
    fn numbers(&self, k: &str) -> &[f64] {
        self.props.get(k).map_or(&[], |p| &p.value.numbers)
    }
    fn word(&self, k: &str) -> &str {
        self.props.get(k).and_then(|p| p.value.words.first()).map_or("", String::as_str)
    }
    fn to(&self, k: &str) -> Option<&str> {
        self.props.get(k)?.to.first().map(String::as_str)
    }

    /// Its place in the one it is in.
    fn place(&self) -> M4 {
        let mut m = ONE;
        for op in self.props.get("xformOpOrder").map_or(&[][..], |p| &p.value.words) {
            let (undone, op) = op.strip_prefix("!invert!").map_or((false, op.as_str()), |o| (true, o));
            let v: Vec<f32> = self.numbers(op).iter().map(|v| *v as f32).collect();
            let three = || (v.len() >= 3).then(|| [v[0], v[1], v[2]]);
            let sign = if undone { -1.0 } else { 1.0 };
            let one = match op.split(':').nth(1).unwrap_or_default() {
                "translate" => three().map(|t| moved(mul(t, sign))),
                "scale" => three().map(|s| scaled(if undone { s.map(|v| if v == 0.0 { 1.0 } else { 1.0 / v }) } else { s })),
                "rotateX" => v.first().map(|a| about(0, a * sign)),
                "rotateY" => v.first().map(|a| about(1, a * sign)),
                "rotateZ" => v.first().map(|a| about(2, a * sign)),
                "orient" => (v.len() >= 4).then(|| turned([v[0] * sign, v[1] * sign, v[2] * sign, v[3]])),
                // (rows, the move in the last: as columns it is the other way round, which is what is wanted)
                "transform" => (v.len() >= 16 && !undone).then(|| std::array::from_fn(|c| std::array::from_fn(|r| v[c * 4 + r]))),
                r if r.starts_with("rotate") => three().map(|v| {
                    let axis = |c: u8| match c {
                        b'X' => about(0, v[0]),
                        b'Y' => about(1, v[1]),
                        _ => about(2, v[2]),
                    };
                    // (the first named is done first)
                    r.bytes().skip(6).fold(ONE, |m, c| times(&axis(c), &m))
                }),
                _ => None,
            };
            if let Some(one) = one {
                m = times(&m, &one);
            }
        }
        m
    }
}

/// Puts a layer into the scene: under the node `over` (none: it is the first, whose own way up and size counts), only what
/// is in `only`.
fn build(b: &[u8], beside: Beside, out: &mut Rig, deep: usize, over: Option<(usize, &str)>) -> Result<(), String> {
    let l = layer(b)?;
    let top = match over {
        Some((n, _)) => n,
        None => {
            let size = l.size.filter(|s| s.is_finite() && *s > 0.0).unwrap_or(0.01) as f32;
            out.nodes.push(Node { rest: times(&if l.up_z { about(0, -90.0) } else { ONE }, &scaled([size; 3])), there: true, ..Node::default() });
            0
        }
    };
    // (a reference without a path is to the layer's main prim)
    let only = over.map(|(_, p)| if p.is_empty() { format!("/{}", l.main) } else { p.to_owned() }).filter(|p| p.len() > 1);
    let within = |path: &str| only.as_ref().is_none_or(|o| path == o || path.strip_prefix(o.as_str()).is_some_and(|r| r.starts_with('/')));
    let by: HashMap<&str, &Prim> = l.prims.iter().map(|p| (p.path.as_str(), p)).collect();
    let mut nodes: HashMap<&str, usize> = HashMap::new();
    let mut looks: HashMap<String, usize> = HashMap::new();
    for p in l.prims.iter().filter(|p| within(&p.path)) {
        let up = parent(&p.path);
        // (what is only a picture for others to use, or is hidden, is not drawn, nor what is in it)
        let shown = p.there && (nodes.contains_key(up) || only.as_deref() == Some(p.path.as_str()) || (only.is_none() && up.is_empty()));
        if !shown || p.word("visibility") == "invisible" || ["guide", "proxy"].contains(&p.word("purpose")) || matches!(p.kind.as_str(), "Material" | "Shader") {
            continue;
        }
        let over = nodes.get(up).copied().unwrap_or(top);
        out.nodes.push(Node { name: p.path.rsplit('/').next().unwrap_or_default().to_owned(), up: Some(over), rest: p.place(), there: true, ..Node::default() });
        let node = out.nodes.len() - 1;
        nodes.insert(&p.path, node);
        if let Some((file, path)) = &p.from
            && deep < 8
            && out.nodes.len() < 100_000
        {
            if file.is_empty() {
                // (another prim of the same layer: read once more from there)
                if *path != p.path && !p.path.starts_with(path.as_str()) {
                    build(b, beside, out, deep + 1, Some((node, path)))?;
                }
            } else if let Some(b) = beside(file) {
                build(&b, beside, out, deep + 1, Some((node, path)))?;
            }
        }
        let solid = solid(p);
        if p.kind != "Mesh" && solid.is_none() {
            continue;
        }
        // (its material, or that of what it is in)
        let bound = |path: &str| {
            let mut at = path;
            while !at.is_empty() {
                if let Some(m) = by.get(at).and_then(|p| p.to("material:binding").or(p.to("material:binding:preview"))) {
                    return Some(m.to_owned());
                }
                at = parent(at);
            }
            None
        };
        let subsets: Vec<(&Prim, Option<String>)> = l.prims.iter().filter(|s| s.kind == "GeomSubset" && parent(&s.path) == p.path && s.to("material:binding").is_some()).map(|s| (s, bound(&s.path))).collect();
        let mut of_face: HashMap<usize, usize> = HashMap::new();
        for (k, (s, _)) in subsets.iter().enumerate() {
            of_face.extend(s.numbers("indices").iter().map(|i| (*i as usize, k + 1)));
        }
        for (k, mut part) in solid.map(|p| vec![(0, p)]).or_else(|| mesh(p, &of_face)).ok_or("USD 里有读不懂的网格")? {
            let m = if k == 0 { bound(&p.path) } else { subsets[k - 1].1.clone() };
            part.name = out.nodes[node].name.clone();
            part.material = m.map(|m| *looks.entry(m.clone()).or_insert_with(|| material(&m, &by, beside, out)));
            // (without one: the colour it is shown in)
            let shown = p.numbers("primvars:displayColor");
            if part.material.is_none() && shown.len() == 3 {
                out.materials.push(Material { base: [shown[0] as f32, shown[1] as f32, shown[2] as f32, 1.0], ..Material::default() });
                part.material = Some(out.materials.len() - 1);
            }
            out.held.push(Held { part, node, skin: None, from: Vec::new(), pulls: Vec::new() });
        }
    }
    Ok(())
}

/// A cube, a ball and their like, told by their measures.
fn solid(p: &Prim) -> Option<Part> {
    let n = |k: &str, d: f32| p.numbers(k).first().map_or(d, |v| *v as f32);
    let (wide, high) = (n("radius", if p.kind == "Capsule" { 0.5 } else { 1.0 }) * 2.0, n("height", if p.kind == "Capsule" { 1.0 } else { 2.0 }));
    let (kind, size) = match p.kind.as_str() {
        "Cube" => (0, [n("size", 2.0); 3]),
        "Sphere" => (1, [wide; 3]),
        "Cylinder" => (2, [wide, high, wide]),
        "Cone" => (3, [wide, high, wide]),
        // (a ball drawn out)
        "Capsule" => (1, [wide, high + wide, wide]),
        "Plane" => (5, [n("width", 2.0), 0.0, n("length", 2.0)]),
        _ => return None,
    };
    let mut part = super::shapes::shape(kind, size, 48).parts.pop()?;
    // (about its middle, along the axis it says)
    let turn = match p.word("axis") {
        "X" => about(2, -90.0),
        "Y" => ONE,
        _ => about(0, 90.0),
    };
    super::ops::place(&mut part, &times(&turn, &moved([0.0, -size[1] / 2.0, 0.0])));
    Some(part)
}

/// A mesh's faces as triangles, apart by the group each is in.
fn mesh(p: &Prim, of_face: &HashMap<usize, usize>) -> Option<Vec<(usize, Part)>> {
    let points = p.numbers("points");
    let (counts, ids) = (p.numbers("faceVertexCounts"), p.numbers("faceVertexIndices"));
    let n = points.len() / 3;
    // (values by corner, vertex or face, straight or through numbers)
    let layer = |k: &str, wide: usize| -> Option<Box<dyn Fn(usize, usize, usize) -> Option<Vec<f32>> + '_>> {
        let v = p.numbers(k);
        let ids = p.numbers(&format!("{k}:indices"));
        if v.is_empty() {
            return None;
        }
        let lies = p.props.get(k).map_or("", |p| p.lies.as_str());
        let count = if ids.is_empty() { v.len() / wide } else { ids.len() };
        let by = match lies {
            "faceVarying" => 0,
            "uniform" => 2,
            "constant" => 3,
            "vertex" | "varying" => 1,
            _ if count == ids.len() => 0,
            _ => 1,
        };
        Some(Box::new(move |corner, vertex, face| {
            let i = [corner, vertex, face, 0][by];
            let i = if ids.is_empty() { i } else { *ids.get(i)? as usize };
            Some(v.get(i.checked_mul(wide)?..i.checked_mul(wide)?.checked_add(wide)?)?.iter().map(|v| *v as f32).collect())
        }))
    };
    let normals = layer("primvars:normals", 3).or_else(|| layer("normals", 3));
    let uvs = ["primvars:st", "primvars:st0", "primvars:UVMap", "primvars:st_0", "primvars:Texture_uv", "primvars:uv"].iter().find_map(|k| layer(k, 2)).or_else(|| {
        let k = p.props.iter().filter(|(k, v)| k.starts_with("primvars:") && !k.contains(":skel:") && !k.ends_with(":indices") && v.value.numbers.len() >= n * 2 && v.lies == "faceVarying" && !k.contains("ormal")).map(|(k, _)| k).min()?;
        layer(k, 2)
    });
    let colors = (p.numbers("primvars:displayColor").len() > 3).then(|| layer("primvars:displayColor", 3)).flatten();
    let left = p.word("orientation") == "leftHanded";
    let mut out: Vec<(usize, Part)> = Vec::new();
    let mut seen: Vec<HashMap<[u32; 9], u32>> = Vec::new();
    let mut corner = 0usize;
    for (face, count) in counts.iter().enumerate() {
        let count = *count as usize;
        let group = of_face.get(&face).copied().unwrap_or(0);
        let k = out.iter().position(|(g, _)| *g == group).unwrap_or_else(|| {
            out.push((group, Part::default()));
            seen.push(HashMap::new());
            out.len() - 1
        });
        let part = &mut out[k].1;
        let mut made = Vec::new();
        for c in corner..corner.checked_add(count)? {
            let v = *ids.get(c)? as usize;
            if v >= n {
                return None;
            }
            let get = |l: &Option<Box<dyn Fn(usize, usize, usize) -> Option<Vec<f32>> + '_>>| l.as_ref().map(|l| l(c, v, face).unwrap_or(vec![0.0; 3]));
            let (a, b, d) = (get(&normals), get(&uvs), get(&colors));
            let bits = |v: &Option<Vec<f32>>, i: usize| v.as_ref().map_or(0, |v| v[i].to_bits());
            let key = [v as u32, bits(&a, 0), bits(&a, 1), bits(&a, 2), bits(&b, 0), bits(&b, 1), bits(&d, 0), bits(&d, 1), bits(&d, 2)];
            made.push(*seen[k].entry(key).or_insert_with(|| {
                part.pos.push([0, 1, 2].map(|i| points[v * 3 + i] as f32));
                part.normals.extend(a.map(|a| unit([a[0], a[1], a[2]])));
                part.uv.extend(b.map(|b| [b[0], 1.0 - b[1]]));
                part.colors.extend(d.map(|d| [d[0], d[1], d[2], 1.0]));
                part.pos.len() as u32 - 1
            }));
        }
        corner += count;
        if left {
            made.reverse();
        }
        if made.len() >= 3 {
            cut(&made, &part.pos, &mut part.tris);
        }
    }
    Some(out)
}

/// A material: UsdPreviewSurface's numbers, or the pictures joined to them.
fn material(path: &str, by: &HashMap<&str, &Prim>, beside: Beside, out: &mut Rig) -> usize {
    let mut m = Material { name: path.rsplit('/').next().unwrap_or_default().to_owned(), ..Material::default() };
    let prim = |to: &str| by.get(to.split('.').next().unwrap_or_default()).copied();
    // (what it is joined to, or the first shader in it that is one)
    let inside = format!("{path}/");
    let surface =
        by.get(path).and_then(|p| p.to("outputs:surface")).and_then(prim).filter(|s| s.word("info:id") == "UsdPreviewSurface").or_else(|| by.values().find(|p| p.path.starts_with(&inside) && p.word("info:id") == "UsdPreviewSurface").copied());
    let Some(s) = surface else {
        out.materials.push(m);
        return out.materials.len() - 1;
    };
    // (through the names a graph hands its values on by)
    let texture = |k: &str| -> Option<&Prim> {
        let mut at = s.to(k)?.to_owned();
        for _ in 0..8 {
            let p = prim(&at)?;
            if !p.word("inputs:file").is_empty() {
                return Some(p);
            }
            at = p.to(at.split('.').nth(1)?)?.to_owned();
        }
        None
    };
    let mut files: HashMap<String, Option<usize>> = HashMap::new();
    let mut picture = |k: &str| -> Option<usize> {
        let file = texture(k)?.word("inputs:file").to_owned();
        *files.entry(file.clone()).or_insert_with(|| {
            let b = beside(&file)?;
            out.images.push(Arc::new(Tex::of(file.rsplit('/').next().unwrap_or_default().rsplit_once('.').map_or(&file, |(s, _)| s), b)));
            Some(out.images.len() - 1)
        })
    };
    let number = |k: &str, d: f32| s.numbers(k).first().map_or(d, |v| *v as f32);
    let three = |k: &str, d: V3| s.numbers(k).get(..3).map_or(d, |v| [v[0] as f32, v[1] as f32, v[2] as f32]);
    let base = three("inputs:diffuseColor", [0.18; 3]);
    m.base = [base[0], base[1], base[2], number("inputs:opacity", 1.0).clamp(0.0, 1.0)];
    m.glow = three("inputs:emissiveColor", [0.0; 3]);
    (m.metallic, m.roughness) = (number("inputs:metallic", 0.0), number("inputs:roughness", 0.5));
    m.base_tex = picture("inputs:diffuseColor");
    m.normal_tex = picture("inputs:normal");
    m.glow_tex = picture("inputs:emissiveColor");
    if m.base_tex.is_some() {
        (m.base[0], m.base[1], m.base[2]) = (1.0, 1.0, 1.0);
    }
    if m.glow_tex.is_some() {
        m.glow = [1.0; 3];
    }
    let (rough, metal) = (picture("inputs:roughness"), picture("inputs:metallic"));
    // (two pictures, or two channels of one: glTF's one, green and blue)
    let channel = |k: &str| match s.to(k).and_then(|t| t.rsplit(':').next()).unwrap_or_default() {
        "g" => 1,
        "b" => 2,
        "a" => 3,
        _ => 0,
    };
    let at = |t: Option<usize>, out: &Rig| t.and_then(|t| out.images[t].image().ok().cloned());
    let (r, k) = (at(rough, out), at(metal, out));
    if let Some((w, h)) = r.as_ref().or(k.as_ref()).map(|p| p.dimensions()) {
        let get = |p: &Option<image::RgbaImage>, c: usize, x: u32, y: u32| p.as_ref().map_or(255, |p| p.get_pixel(x * p.width() / w, y * p.height() / h)[c]);
        let (cr, cm) = (channel("inputs:roughness"), channel("inputs:metallic"));
        let both = image::RgbaImage::from_fn(w, h, |x, y| image::Rgba([255, get(&r, cr, x, y), get(&k, cm, x, y), 255]));
        out.images.push(Arc::new(Tex::png("metallic_roughness", &both)));
        m.metal_tex = Some(out.images.len() - 1);
        m.roughness = if r.is_some() { 1.0 } else { m.roughness };
        m.metallic = if k.is_some() { 1.0 } else { m.metallic };
    }
    let cut_at = number("inputs:opacityThreshold", 0.0);
    if cut_at > 0.0 {
        m.alpha = Alpha::Cut(cut_at);
    } else if m.base[3] < 1.0 || s.to("inputs:opacity").is_some() {
        m.alpha = Alpha::Blend;
        m.base[3] = if s.to("inputs:opacity").is_some() { 1.0 } else { m.base[3] };
    }
    out.materials.push(m);
    out.materials.len() - 1
}

// ---------------------------------------------------------------- as text

struct Words<'a> {
    s: &'a str,
    at: usize,
}

impl<'a> Words<'a> {
    fn skip(&mut self) {
        let b = self.s.as_bytes();
        while let Some(c) = b.get(self.at) {
            match c {
                b'#' => self.at += b[self.at..].iter().position(|c| *c == b'\n').unwrap_or(b.len() - self.at),
                c if c.is_ascii_whitespace() || *c == b';' => self.at += 1,
                _ => break,
            }
        }
    }
    fn peek(&mut self) -> u8 {
        self.skip();
        self.s.as_bytes().get(self.at).copied().unwrap_or(0)
    }
    fn take(&mut self, c: u8) -> bool {
        let is = self.peek() == c;
        self.at += usize::from(is);
        is
    }
    /// A name with all that may be in one (`primvars:st.connect`, `float3[]`).
    fn word(&mut self) -> &'a str {
        self.skip();
        let rest = &self.s[self.at..];
        let end = rest.find(|c: char| !(c.is_alphanumeric() || "_:.-+!".contains(c))).unwrap_or(rest.len());
        let end = if end > 0 && rest[end..].starts_with("[]") { end + 2 } else { end };
        self.at += end;
        &rest[..end]
    }
    /// What is between two marks (`"…"`, `@…@`, `<…>`), three of them too.
    fn between(&mut self, open: &str, close: &str) -> Option<&'a str> {
        let rest = self.s.get(self.at..)?;
        let (open, close) = if rest.starts_with(&open.repeat(3)) && open != "<" { (open.repeat(3), close.repeat(3)) } else { (open.to_owned(), close.to_owned()) };
        let inner = rest.strip_prefix(open.as_str())?;
        let mut end = inner.find(close.as_str())?;
        while open.starts_with('"') && inner[..end].ends_with('\\') {
            end += 1 + inner[end + 1..].find(close.as_str())?;
        }
        self.at += open.len() + end + close.len();
        Some(&inner[..end])
    }

    /// A value: all its numbers and words in a row.
    fn value(&mut self, out: &mut Kept, deep: usize) -> Option<()> {
        if deep > 32 {
            return None;
        }
        match self.peek() {
            open @ (b'(' | b'[') => {
                self.at += 1;
                let close = if open == b'(' { b')' } else { b']' };
                while !self.take(close) {
                    self.value(out, deep + 1)?;
                    self.take(b',');
                }
            }
            b'{' => {
                // (a dictionary, or values by time: nothing here is one)
                self.at += 1;
                while !self.take(b'}') {
                    match self.peek() {
                        0 => return None,
                        b'"' => drop(self.between("\"", "\"")?),
                        b'\'' => drop(self.between("'", "'")?),
                        b'{' | b'[' | b'(' | b'@' | b'<' => self.value(&mut Kept::default(), deep + 1)?,
                        _ if self.word().is_empty() => self.at += self.s[self.at..].chars().next()?.len_utf8(),
                        _ => {}
                    }
                }
            }
            b'"' => out.words.push(self.between("\"", "\"")?.to_owned()),
            b'\'' => out.words.push(self.between("'", "'")?.to_owned()),
            b'@' => {
                let file = self.between("@", "@")?.to_owned();
                out.words.push(file);
                // (`@file@</Prim>`: the path is the word after)
                if self.s[self.at..].starts_with('<') {
                    out.words.push(self.between("<", ">")?.to_owned());
                }
            }
            b'<' => out.words.push(self.between("<", ">")?.to_owned()),
            _ => {
                let w = self.word();
                if w.is_empty() {
                    return None;
                }
                match w {
                    "true" => out.numbers.push(1.0),
                    "false" => out.numbers.push(0.0),
                    w => match w.parse() {
                        Ok(v) => out.numbers.push(v),
                        Err(_) => out.words.push(w.to_owned()),
                    },
                }
            }
        }
        Some(())
    }

    /// What is said in round brackets after something: its names and values.
    fn about(&mut self) -> Option<Vec<(String, Kept)>> {
        let mut out = Vec::new();
        if !self.take(b'(') {
            return Some(out);
        }
        while !self.take(b')') {
            if self.peek() == b'"' {
                self.between("\"", "\"")?;
                continue;
            }
            let mut w = self.word();
            if ["prepend", "append", "add", "delete", "reorder"].contains(&w) {
                w = self.word();
            }
            if w.is_empty() && !self.take(b',') {
                return None;
            }
            // (`dictionary customData = …`)
            while !w.is_empty() && self.peek() != b'=' && self.peek() != b')' {
                w = self.word();
            }
            if self.take(b'=') {
                let mut v = Kept::default();
                self.value(&mut v, 0)?;
                out.push((w.to_owned(), v));
            }
        }
        Some(out)
    }
}

fn written(s: &str) -> Result<Layer, String> {
    fn inside(w: &mut Words, path: &str, there: bool, out: &mut Layer, at: Option<usize>, deep: usize) -> Option<()> {
        if deep > 128 {
            return None;
        }
        loop {
            match w.peek() {
                0 => return at.is_none().then_some(()),
                b'}' => {
                    w.at += 1;
                    return Some(());
                }
                _ => {}
            }
            let mut first = w.word();
            match first {
                "def" | "over" | "class" => {
                    let kind = if w.peek() == b'"' { "" } else { w.word() };
                    w.skip();
                    let name = w.between("\"", "\"")?;
                    let said = w.about()?;
                    let mut p = Prim { kind: kind.to_owned(), path: format!("{path}/{name}"), there: there && first == "def", ..Prim::default() };
                    let from = said.iter().find(|(k, v)| (k == "references" || k == "payload") && !v.words.is_empty());
                    // (`@file@</Prim>`, `@file@`, `</Prim>`)
                    p.from = from.map(|(_, v)| if v.words[0].starts_with('/') { (String::new(), v.words[0].clone()) } else { (v.words[0].clone(), v.words.get(1).filter(|w| w.starts_with('/')).cloned().unwrap_or_default()) });
                    let (path, there) = (p.path.clone(), p.there);
                    out.prims.push(p);
                    let k = out.prims.len() - 1;
                    if w.take(b'{') {
                        inside(w, &path, there, out, Some(k), deep + 1)?;
                    }
                }
                "variantSet" => {
                    // (which one is picked is not followed: none of them)
                    w.skip();
                    w.between("\"", "\"")?;
                    w.take(b'=');
                    w.value(&mut Kept::default(), 0)?;
                }
                "" => return None,
                _ => {
                    while ["custom", "uniform", "varying", "prepend", "append", "add", "delete", "reorder", "config"].contains(&first) {
                        first = w.word();
                    }
                    let name = w.word();
                    if name.is_empty() {
                        return None;
                    }
                    let mut v = Kept::default();
                    if w.take(b'=') {
                        w.value(&mut v, 0)?;
                    }
                    let said = w.about()?;
                    let Some(p) = at.map(|k| &mut out.prims[k]) else { continue };
                    let (name, joined) = name.strip_suffix(".connect").map_or((name, false), |n| (n, true));
                    if name.ends_with(".timeSamples") {
                        continue;
                    }
                    let prop = p.props.entry(name.to_owned()).or_default();
                    if joined || first == "rel" {
                        prop.to = v.words;
                    } else {
                        // (as text a turn has its real part first)
                        if first.starts_with("quat") && v.numbers.len() == 4 {
                            v.numbers.rotate_left(1);
                        }
                        prop.value = v;
                    }
                    if let Some((_, l)) = said.into_iter().find(|(k, _)| k == "interpolation") {
                        prop.lies = l.words.into_iter().next().unwrap_or_default();
                    }
                }
            }
        }
    }
    let mut w = Words { s, at: 0 };
    let mut out = Layer::default();
    for (k, v) in w.about().ok_or(BAD)? {
        match k.as_str() {
            "upAxis" => out.up_z = v.words.first().is_some_and(|a| a == "Z"),
            "metersPerUnit" => out.size = v.numbers.first().copied(),
            "defaultPrim" => out.main = v.words.first().cloned().unwrap_or_default(),
            _ => {}
        }
    }
    inside(&mut w, "", true, &mut out, None, 0).ok_or(BAD)?;
    Ok(out)
}

// ---------------------------------------------------------------- packed

/// LZ4's block, which becomes `size` bytes at most.
fn lz4(b: &[u8], size: usize) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    let mut at = 0;
    let long = |at: &mut usize, n: usize| -> Option<usize> {
        let mut n = n;
        if n == 15 {
            loop {
                let c = *b.get(*at)?;
                *at += 1;
                n += c as usize;
                if c < 255 {
                    break;
                }
            }
        }
        Some(n)
    };
    while at < b.len() {
        let c = b[at] as usize;
        at += 1;
        let n = long(&mut at, c >> 4)?;
        out.extend(b.get(at..at.checked_add(n)?)?);
        at += n;
        if at >= b.len() {
            break;
        }
        let back = u16::from_le_bytes([*b.get(at)?, *b.get(at + 1)?]) as usize;
        at += 2;
        let n = long(&mut at, c & 15)? + 4;
        let from = out.len().checked_sub(back).filter(|_| back > 0)?;
        if out.len() + n > size {
            return None;
        }
        for i in from..from + n {
            out.push(out[i]);
        }
    }
    (out.len() <= size).then_some(out)
}

/// The same in pieces, as USD writes it.
fn pieces(b: &[u8], size: usize) -> Option<Vec<u8>> {
    let (count, mut b) = (*b.first()?, &b[1..]);
    if count == 0 {
        return lz4(b, size);
    }
    let mut out = Vec::new();
    for _ in 0..count {
        let n = u32::from_le_bytes(b.get(..4)?.try_into().ok()?) as usize;
        out.extend(lz4(b.get(4..n.checked_add(4)?)?, size.checked_sub(out.len())?)?);
        b = &b[4 + n..];
    }
    Some(out)
}

struct Crate<'a> {
    b: &'a [u8],
    version: [u8; 2],
    tokens: Vec<String>,
    strings: Vec<u32>,
    paths: Vec<String>,
}

impl Crate<'_> {
    fn n64(&self, at: usize) -> Option<usize> {
        usize::try_from(u64::from_le_bytes(self.b.get(at..at.checked_add(8)?)?.try_into().ok()?)).ok()
    }
    fn n32(&self, at: usize) -> Option<u32> {
        Some(u32::from_le_bytes(self.b.get(at..at.checked_add(4)?)?.try_into().ok()?))
    }

    /// `n` whole numbers, each told by how far it is from the last (`wide`: 4 or 8 bytes); `at` goes past them.
    fn ints(&self, at: &mut usize, n: usize, wide: usize) -> Option<Vec<i64>> {
        if n == 0 {
            return Some(Vec::new());
        }
        let size = self.n64(*at)?;
        let raw = self.b.get(*at + 8..(*at + 8).checked_add(size)?)?;
        *at += 8 + size;
        // (one that never changes still has two bits each)
        if n > size.saturating_mul(1100) || n > MOST {
            return None;
        }
        let codes = (n * 2).div_ceil(8);
        let b = pieces(raw, wide + codes + n * wide)?;
        let int = |b: &[u8]| {
            let mut w = [if b.last().is_some_and(|c| c & 128 != 0) { 0xFF } else { 0 }; 8];
            w[..b.len()].copy_from_slice(b);
            i64::from_le_bytes(w)
        };
        let common = int(b.get(..wide)?);
        let (code, mut at) = (b.get(wide..wide + codes)?, wide + codes);
        let (mut last, mut out) = (0i64, Vec::with_capacity(n));
        for i in 0..n {
            let step = match code[i / 4] >> (i % 4 * 2) & 3 {
                0 => common,
                k => {
                    let size = (wide / 4) << (k - 1);
                    at += size;
                    int(b.get(at - size..at)?)
                }
            };
            last = if wide == 4 { i64::from((last as i32).wrapping_add(step as i32)) } else { last.wrapping_add(step) };
            out.push(last);
        }
        Some(out)
    }

    fn token(&self, i: usize) -> Option<String> {
        self.tokens.get(i).cloned()
    }
    fn string(&self, i: usize) -> Option<String> {
        self.token(*self.strings.get(i)? as usize)
    }
    fn path(&self, i: usize) -> Option<String> {
        self.paths.get(i).cloned()
    }

    /// A value: how it is kept, and where or what it is.
    fn value(&self, rep: u64) -> Option<Kept> {
        let (list, inside, packed) = (rep >> 63 & 1 == 1, rep >> 62 & 1 == 1, rep >> 61 & 1 == 1);
        let (kind, what) = (rep >> 48 & 0xFF, (rep & 0xFFFF_FFFF_FFFF) as usize);
        let mut out = Kept::default();
        // (what a number of it is kept as, and how many make one)
        let (size, wide): (usize, usize) = match kind {
            1 | 2 => (1, 1),
            3 | 4 => (4, 1),
            5 | 6 => (8, 1),
            7 => (2, 1),
            8 => (4, 1),
            9 => (8, 1),
            13 => (8, 4),
            14 => (8, 9),
            15 => (8, 16),
            16 => (8, 4),
            17 => (4, 4),
            18 => (2, 4),
            19..=30 => ([8, 4, 2, 4][(kind as usize - 19) % 4], 2 + (kind as usize - 19) / 4),
            10..=12 => (4, 1),
            _ => (0, 0),
        };
        let whole = matches!(kind, 1..=6 | 22 | 26 | 30);
        let number = |b: &[u8]| -> f64 {
            match (whole, b.len(), kind) {
                (true, 1, _) => f64::from(b[0]),
                (true, 4, 4) => f64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]])),
                (true, 4, _) => f64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]])),
                (true, ..) => i64::from_le_bytes(b.try_into().unwrap_or_default()) as f64,
                (_, 2, _) => f64::from(pose::half(u16::from_le_bytes([b[0], b[1]]))),
                (_, 4, _) => f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
                _ => f64::from_le_bytes(b.try_into().unwrap_or_default()),
            }
        };
        if list {
            if what == 0 || size == 0 {
                return Some(out);
            }
            let mut at = what;
            if self.version < [0, 5] {
                at += 4;
            }
            let n = if self.version < [0, 7] {
                at += 4;
                self.n32(at - 4)? as usize
            } else {
                at += 8;
                self.n64(at - 8)?
            };
            if n.checked_mul(wide)? > MOST {
                return None;
            }
            if packed && n >= 16 && wide == 1 {
                if matches!(kind, 3..=6) {
                    out.numbers = self.ints(&mut at, n, size)?.into_iter().map(|v| if kind == 4 { f64::from(v as u32) } else { v as f64 }).collect();
                    return Some(out);
                }
                at += 1;
                match self.b.get(at - 1)? {
                    b'i' => out.numbers = self.ints(&mut at, n, 4)?.into_iter().map(|v| v as f64).collect(),
                    b't' => {
                        let k = self.n32(at)? as usize;
                        let of: Vec<f64> = self.b.get(at + 4..(at + 4).checked_add(k.checked_mul(size)?)?)?.chunks_exact(size).map(number).collect();
                        at += 4 + k * size;
                        out.numbers = self.ints(&mut at, n, 4)?.into_iter().map(|i| of.get(i as usize).copied()).collect::<Option<_>>()?;
                    }
                    _ => return None,
                }
                return Some(out);
            }
            let b = self.b.get(at..at.checked_add(n * wide * size)?)?;
            match kind {
                10..=12 => out.words = b.chunks_exact(4).map(|c| self.named(kind, u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize)).collect::<Option<_>>()?,
                _ => out.numbers = b.chunks_exact(size).map(number).collect(),
            }
            return Some(out);
        }
        let raw = rep.to_le_bytes();
        match kind {
            10..=12 => {
                let i = if inside { what } else { self.n32(what)? as usize };
                out.words.push(self.named(kind, i)?);
            }
            41 | 40 => {
                let n = self.n64(what)?;
                for i in 0..n.min(self.b.len() / 4) {
                    let k = self.n32(what + 8 + i * 4)? as usize;
                    out.words.push(if kind == 41 { self.token(k)? } else { self.path(k)? });
                }
            }
            // (lists to put before or after others: which is not asked)
            32 | 34 => {
                let mut at = what + 1;
                let has = *self.b.get(what)?;
                for bit in [1, 2, 5, 6, 3, 4] {
                    if has >> bit & 1 == 0 {
                        continue;
                    }
                    let n = self.n64(at)?;
                    at += 8;
                    for _ in 0..n.min(self.b.len() / 4) {
                        let k = self.n32(at)? as usize;
                        at += 4;
                        // (not what is taken out)
                        if bit != 3 && bit != 4 {
                            out.words.push(if kind == 32 { self.token(k)? } else { self.path(k)? });
                        }
                    }
                }
            }
            // (references, payloads: the first one's file and prim)
            35 | 55 => {
                if [1, 2, 5, 6].iter().any(|b| self.b.get(what).is_some_and(|h| h >> b & 1 == 1)) && self.n64(what + 1)? > 0 {
                    out.words = vec![self.string(self.n32(what + 9)? as usize)?, self.path(self.n32(what + 13)? as usize).unwrap_or_default()];
                }
            }
            47 => out.words = vec![self.string(self.n32(what)? as usize)?, self.path(self.n32(what + 4)? as usize).unwrap_or_default()],
            42 => out.numbers.push(what as f64),
            _ if size == 0 => {}
            _ if inside => match kind {
                // (small whole numbers a byte each; of a matrix those across it)
                13..=15 => {
                    let n = [2, 3, 4][kind as usize - 13];
                    out.numbers = (0..n * n).map(|i| if i % (n + 1) == 0 { f64::from(raw[i / (n + 1)] as i8) } else { 0.0 }).collect();
                }
                19..=30 => out.numbers = raw[..wide].iter().map(|v| f64::from(*v as i8)).collect(),
                // (a long one as a short one where that is the same)
                9 => out.numbers.push(f64::from(f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))),
                5 | 6 => out.numbers.push(f64::from(i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))),
                _ => out.numbers.push(number(&raw[..size])),
            },
            _ => out.numbers = self.b.get(what..what.checked_add(size * wide)?)?.chunks_exact(size).map(number).collect(),
        }
        Some(out)
    }

    fn named(&self, kind: u64, i: usize) -> Option<String> {
        if kind == 10 { self.string(i) } else { self.token(i) }
    }
}

fn packed(b: &[u8]) -> Option<Layer> {
    let mut c = Crate { b, version: [*b.get(8)?, *b.get(9)?], tokens: Vec::new(), strings: Vec::new(), paths: Vec::new() };
    if c.version < [0, 4] {
        return None;
    }
    let toc = c.n64(16)?;
    let mut parts: HashMap<String, usize> = HashMap::new();
    for i in 0..c.n64(toc)?.min(64) {
        let at = toc + 8 + i * 32;
        parts.insert(String::from_utf8_lossy(b.get(at..at + 16)?).trim_end_matches('\0').to_owned(), c.n64(at + 16)?);
    }
    let part = |n: &str| parts.get(n).copied();
    let at = part("TOKENS")?;
    let (size, held) = (c.n64(at + 8)?, c.n64(at + 16)?);
    let raw = b.get(at + 24..(at + 24).checked_add(held)?)?;
    c.tokens = pieces(raw, size.min(raw.len().checked_mul(300)?))?.split(|c| *c == 0).map(|t| String::from_utf8_lossy(t).into_owned()).collect();
    let at = part("STRINGS")?;
    let n = c.n64(at)?;
    c.strings = b.get(at + 8..(at + 8).checked_add(n.checked_mul(4)?)?)?.chunks_exact(4).map(|v| u32::from_le_bytes([v[0], v[1], v[2], v[3]])).collect();
    let mut at = part("FIELDS")?;
    let n = c.n64(at)?;
    at += 8;
    let names = c.ints(&mut at, n, 4)?;
    let size = c.n64(at)?;
    let reps: Vec<u64> = pieces(b.get(at + 8..(at + 8).checked_add(size)?)?, n.checked_mul(8)?)?.chunks_exact(8).map(|v| u64::from_le_bytes([v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]])).collect();
    let mut at = part("FIELDSETS")?;
    let n = c.n64(at)?;
    at += 8;
    let sets = c.ints(&mut at, n, 4)?;
    // (paths: each hangs from the one before, or stands beside it)
    let mut at = part("PATHS")?;
    let (all, n) = (c.n64(at)?, c.n64(at + 8)?);
    at += 16;
    let (ids, names_, jumps) = (c.ints(&mut at, n, 4)?, c.ints(&mut at, n, 4)?, c.ints(&mut at, n, 4)?);
    if all > ids.len().max(1).checked_mul(4)? {
        return None;
    }
    c.paths = vec![String::new(); all];
    let mut todo = vec![(0usize, None::<String>)];
    let mut left = n * 2 + 1;
    let mut room = 1usize << 29;
    while let Some((mut i, mut up)) = todo.pop() {
        loop {
            left = left.checked_sub(1)?;
            let path = match &up {
                None => String::new(),
                Some(up) => {
                    let name = *names_.get(i)?;
                    format!("{up}{}{}", if name < 0 { '.' } else { '/' }, c.tokens.get(name.unsigned_abs() as usize)?)
                }
            };
            room = room.checked_sub(path.len())?;
            *c.paths.get_mut(usize::try_from(*ids.get(i)?).ok()?)? = path.clone();
            let jump = *jumps.get(i)?;
            let (child, sibling) = (jump > 0 || jump == -1, jump >= 0);
            if child {
                if sibling {
                    todo.push((i + jump as usize, up.clone()));
                }
                up = Some(path);
            } else if up.is_none() {
                up = Some(String::new());
            }
            i += 1;
            if !child && !sibling {
                break;
            }
        }
    }
    let mut at = part("SPECS")?;
    let n = c.n64(at)?;
    at += 8;
    let (of, fields, kinds) = (c.ints(&mut at, n, 4)?, c.ints(&mut at, n, 4)?, c.ints(&mut at, n, 4)?);
    let mut out = Layer::default();
    let mut index: HashMap<String, usize> = HashMap::new();
    let mut props: Vec<(String, String, Prop)> = Vec::new();
    for ((path, set), kind) in of.iter().zip(&fields).zip(&kinds) {
        let path = c.paths.get(usize::try_from(*path).ok()?)?.clone();
        let mut get: HashMap<&str, u64> = HashMap::new();
        for f in sets.get(usize::try_from(*set).ok()?..)?.iter().take_while(|f| **f != -1 && **f != i64::from(u32::MAX)) {
            let f = usize::try_from(*f).ok()?;
            get.insert(c.tokens.get(usize::try_from(*names.get(f)?).ok()?)?, *reps.get(f)?);
        }
        let value = |k: &str| get.get(k).map(|r| c.value(*r).unwrap_or_default()).unwrap_or_default();
        let word = |k: &str| value(k).words.into_iter().next().unwrap_or_default();
        match kind {
            7 => {
                out.up_z = word("upAxis") == "Z";
                out.size = value("metersPerUnit").numbers.first().copied();
                out.main = word("defaultPrim");
            }
            6 => {
                let mut p = Prim { kind: word("typeName"), there: value("specifier").numbers.first() == Some(&0.0), ..Prim::default() };
                p.from = ["references", "payload"].iter().map(|k| value(k).words).find(|w| w.len() == 2 && w.iter().any(|w| !w.is_empty())).map(|mut w| (std::mem::take(&mut w[0]), std::mem::take(&mut w[1])));
                p.path = path.clone();
                index.insert(path, out.prims.len());
                out.prims.push(p);
            }
            1 | 8 => {
                let Some((prim, name)) = path.rsplit_once('.') else { continue };
                props.push((prim.to_owned(), name.to_owned(), Prop { value: value("default"), to: value(if *kind == 1 { "connectionPaths" } else { "targetPaths" }).words, lies: word("interpolation") }));
            }
            _ => {}
        }
    }
    for (prim, name, p) in props {
        if let Some(i) = index.get(&prim) {
            out.prims[*i].props.insert(name, p);
        }
    }
    // (over what is in it, whatever order they are kept in)
    out.prims.sort_by(|a, b| a.path.split('/').count().cmp(&b.path.split('/').count()));
    let hidden: std::collections::HashSet<String> = out.prims.iter().filter(|p| !p.there).map(|p| p.path.clone()).collect();
    for p in &mut out.prims {
        p.there &= !hidden.contains(parent(&p.path));
    }
    Some(out)
}
