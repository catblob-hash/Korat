//! 3MF: a ZIP of XML, Z up, in the unit it names. Its core is read (meshes, components, base materials' colours) and
//! written (a mesh a part, its base colour); pictures on surfaces are not.

use std::collections::HashMap;

use super::math::*;
use super::obj::{linear, screen};
use super::{Material, Part, Scene, ops, stl, zip};

/// A tag of XML: its name without its namespace, its attributes, whether it opens or closes.
struct Tag<'a> {
    name: &'a str,
    rest: &'a str,
    close: bool,
}

impl<'a> Tag<'a> {
    fn get(&self, key: &str) -> Option<&'a str> {
        let mut at = self.rest;
        while let Some(eq) = at.find('=') {
            let name = at[..eq].trim().rsplit(':').next().unwrap_or_default();
            let value = at[eq + 1..].trim_start();
            let quote = value.chars().next()?;
            let end = value.get(1..)?.find(quote)? + 1;
            if name == key {
                return Some(&value[1..end]);
            }
            at = &value[end + 1..];
        }
        None
    }
    fn num<T: std::str::FromStr>(&self, key: &str) -> Option<T> {
        self.get(key)?.trim().parse().ok()
    }
}

fn tags(xml: &str) -> impl Iterator<Item = Tag<'_>> {
    xml.split('<').skip(1).filter_map(|s| {
        let s = &s[..s.find('>')?];
        let close = s.starts_with('/');
        let s = s.trim_start_matches('/').trim_end_matches('/');
        let (name, rest) = s.split_once(char::is_whitespace).unwrap_or((s, ""));
        (!name.starts_with(['?', '!'])).then(|| Tag { name: name.rsplit(':').next().unwrap_or(name), rest, close })
    })
}

#[derive(Default)]
struct Object {
    name: String,
    color: Option<(u32, usize)>,
    pos: Vec<V3>,
    tris: Vec<([u32; 3], Option<(u32, usize)>)>,
    /// Others it is made of: (file, id), where.
    of: Vec<((String, u32), M4)>,
}

fn matrix(s: Option<&str>) -> M4 {
    let v: Vec<f32> = s.unwrap_or_default().split_ascii_whitespace().filter_map(|x| x.parse().ok()).collect();
    if v.len() != 12 {
        return ONE;
    }
    std::array::from_fn(|c| std::array::from_fn(|r| if r < 3 { v[c * 3 + r] } else { f32::from(u8::from(c == 3)) }))
}

fn color(s: &str) -> Option<[f32; 4]> {
    let h = s.trim().strip_prefix('#')?;
    let v = |i: usize| u8::from_str_radix(h.get(i * 2..i * 2 + 2)?, 16).ok().map(|x| f32::from(x) / 255.0);
    Some([linear(v(0)?), linear(v(1)?), linear(v(2)?), v(3).unwrap_or(1.0)])
}

pub fn read(b: &[u8]) -> Result<Scene, String> {
    let files = zip::read(b)?;
    let mut objects: HashMap<(String, u32), Object> = HashMap::new();
    let mut colors: HashMap<(String, u32), Vec<[f32; 4]>> = HashMap::new();
    let mut build: Vec<((String, u32), M4)> = Vec::new();
    let mut unit = 0.001;
    // (the main one is the file the relations name; the others hold parts of it, as slicers write)
    let clean = |s: &str| s.trim_start_matches('/').to_owned();
    let main = files
        .iter()
        .find(|(n, _)| n == "_rels/.rels")
        .and_then(|(_, b)| tags(&String::from_utf8_lossy(b)).find(|t| t.name == "Relationship" && t.get("Type").is_some_and(|t| t.ends_with("3dmodel"))).and_then(|t| t.get("Target").map(clean)))
        .or_else(|| files.iter().map(|(n, _)| n).find(|n| n.ends_with(".model")).cloned())
        .ok_or("3MF 里没有模型")?;
    for (file, bytes) in files.iter().filter(|(n, _)| n.ends_with(".model")) {
        let xml = String::from_utf8_lossy(bytes);
        let (mut id, mut group) = (0, 0);
        for t in tags(&xml).filter(|t| !t.close) {
            let key = |n: u32| (file.clone(), n);
            match t.name {
                "model" if *file == main => {
                    unit = match t.get("unit") {
                        Some("micron") => 1e-6,
                        Some("centimeter") => 0.01,
                        Some("inch") => 0.0254,
                        Some("foot") => 0.3048,
                        Some("meter") => 1.0,
                        _ => 0.001,
                    }
                }
                "basematerials" | "colorgroup" => group = t.num("id").unwrap_or(0),
                "base" => colors.entry(key(group)).or_default().push(t.get("displaycolor").and_then(color).unwrap_or([1.0; 4])),
                "color" => colors.entry(key(group)).or_default().push(t.get("color").and_then(color).unwrap_or([1.0; 4])),
                "object" => {
                    id = t.num("id").ok_or("3MF 读不懂")?;
                    let o = objects.entry(key(id)).or_default();
                    o.name = t.get("name").unwrap_or_default().to_owned();
                    o.color = t.num("pid").map(|p| (p, t.num("pindex").unwrap_or(0)));
                }
                "vertex" => objects.entry(key(id)).or_default().pos.push([t.num("x").unwrap_or(0.0), t.num("y").unwrap_or(0.0), t.num("z").unwrap_or(0.0)]),
                "triangle" => {
                    let o = objects.entry(key(id)).or_default();
                    let (Some(a), Some(b), Some(c)) = (t.num("v1"), t.num("v2"), t.num("v3")) else { return Err("3MF 里有读不懂的面".into()) };
                    let own = t.num("p1").map(|i| (t.num("pid").or(o.color.map(|c| c.0)).unwrap_or(0), i));
                    o.tris.push(([a, b, c], own));
                }
                "component" => {
                    let from = t.get("path").map(clean).unwrap_or_else(|| file.clone());
                    objects.entry(key(id)).or_default().of.push(((from, t.num("objectid").unwrap_or(0)), matrix(t.get("transform"))));
                }
                "item" if *file == main => build.push(((t.get("path").map(clean).unwrap_or_else(|| file.clone()), t.num("objectid").unwrap_or(0)), matrix(t.get("transform")))),
                _ => {}
            }
        }
    }
    if build.is_empty() {
        build = objects.keys().filter(|k| k.0 == main).map(|k| (k.clone(), ONE)).collect();
        build.sort_by_key(|(k, _)| k.1);
    }
    let mut s = Scene::default();
    // (Z up, in its unit)
    let up = times(&about(0, -90.0), &scaled([unit; 3]));
    let mut todo: Vec<((String, u32), M4, usize)> = build.into_iter().rev().map(|(k, m)| (k, times(&up, &m), 0)).collect();
    let mut made: Vec<[f32; 4]> = Vec::new();
    while let Some((k, m, deep)) = todo.pop() {
        let Some(o) = objects.get(&k).filter(|_| deep < 16 && s.parts.len() < 100_000) else { continue };
        todo.extend(o.of.iter().rev().map(|(k, c)| (k.clone(), times(&m, c), deep + 1)));
        // (a part a colour)
        let mut by: Vec<(Option<(u32, usize)>, Vec<[u32; 3]>)> = Vec::new();
        for (t, own) in &o.tris {
            let c = own.or(o.color);
            match by.iter_mut().rev().find(|(x, _)| *x == c) {
                Some((_, v)) => v.push(*t),
                None => by.push((c, vec![*t])),
            }
        }
        for (c, tris) in by {
            let shade = c.and_then(|(g, i)| colors.get(&(k.0.clone(), g))?.get(i).copied());
            let material = shade.map(|c| {
                made.iter().position(|x| *x == c).unwrap_or_else(|| {
                    made.push(c);
                    s.materials.push(Material { base: c, ..Material::default() });
                    made.len() - 1
                })
            });
            let mut p = Part { name: o.name.clone(), material, pos: o.pos.clone(), tris, ..Part::default() };
            if p.tris.iter().flatten().any(|i| *i as usize >= p.pos.len()) {
                return Err("3MF 的面指到了没有的顶点".into());
            }
            ops::place(&mut p, &m);
            ops::weld(&mut p, 0.0);
            ops::creased(&mut p, stl::SHARP);
            s.parts.push(p);
        }
    }
    Ok(s)
}

pub fn write(s: &Scene) -> Vec<u8> {
    use std::fmt::Write;
    let esc = |t: &str| t.replace('&', "&amp;").replace('<', "&lt;").replace('"', "&quot;");
    let mut x =
        String::from("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<model unit=\"millimeter\" xml:lang=\"en-US\" xmlns=\"http://schemas.microsoft.com/3dmanufacturing/core/2015/02\">\n<metadata name=\"Application\">Korat</metadata>\n<resources>\n");
    if !s.materials.is_empty() {
        x += "<basematerials id=\"1\">\n";
        for (i, m) in s.materials.iter().enumerate() {
            let c = ops::overall(s, m);
            let hex = [screen(c[0]), screen(c[1]), screen(c[2]), c[3]].map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8);
            let name = if m.name.is_empty() { format!("material {}", i + 1) } else { esc(&m.name) };
            let _ = writeln!(x, "<base name=\"{name}\" displaycolor=\"#{:02X}{:02X}{:02X}{:02X}\"/>", hex[0], hex[1], hex[2], hex[3]);
        }
        x += "</basematerials>\n";
    }
    for (i, p) in s.parts.iter().enumerate() {
        // (corners at one place are one: a printer wants it closed)
        let mut p = Part { normals: Vec::new(), uv: Vec::new(), colors: Vec::new(), ..p.clone() };
        ops::weld(&mut p, 0.0);
        let _ = write!(x, "<object id=\"{}\" type=\"model\"", i + 2);
        if !p.name.is_empty() {
            let _ = write!(x, " name=\"{}\"", esc(&p.name));
        }
        if let Some(m) = p.material {
            let _ = write!(x, " pid=\"1\" pindex=\"{m}\"");
        }
        x += "><mesh><vertices>\n";
        for v in &p.pos {
            let _ = writeln!(x, "<vertex x=\"{}\" y=\"{}\" z=\"{}\"/>", v[0] * 1000.0, -v[2] * 1000.0, v[1] * 1000.0);
        }
        x += "</vertices><triangles>\n";
        for t in &p.tris {
            let _ = writeln!(x, "<triangle v1=\"{}\" v2=\"{}\" v3=\"{}\"/>", t[0], t[1], t[2]);
        }
        x += "</triangles></mesh></object>\n";
    }
    x += "</resources>\n<build>\n";
    for i in 0..s.parts.len() {
        let _ = writeln!(x, "<item objectid=\"{}\"/>", i + 2);
    }
    x += "</build>\n</model>\n";
    zip::write(&[
        ("[Content_Types].xml", b"<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\"><Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/><Default Extension=\"model\" ContentType=\"application/vnd.ms-package.3dmanufacturing-3dmodel+xml\"/></Types>"),
        ("_rels/.rels", b"<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\"><Relationship Target=\"/3D/3dmodel.model\" Id=\"rel0\" Type=\"http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel\"/></Relationships>"),
        ("3D/3dmodel.model", x.as_bytes()),
    ])
}
