//! Wavefront OBJ with its MTL, and OFF.

use std::collections::HashMap;

use super::math::*;
use super::{Alpha, Material, Part, Scene, Tex};

fn num(s: Option<&str>) -> Option<f32> {
    s?.parse().ok()
}
fn three(it: &mut std::str::SplitAsciiWhitespace) -> Option<V3> {
    Some([num(it.next())?, num(it.next())?, num(it.next())?])
}

/// A shade as screens have it (0–1) made linear, and back.
pub fn linear(v: f32) -> f32 {
    if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
}
pub fn screen(v: f32) -> f32 {
    if v <= 0.003_130_8 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 }
}

/// Cuts a face of any number of corners into triangles: a fan, or ears where it is not convex.
pub(super) fn cut(face: &[u32], pos: &[V3], out: &mut Vec<[u32; 3]>) {
    if face.len() == 3 {
        out.push([face[0], face[1], face[2]]);
        return;
    }
    // (no face anybody made: looking for its ears would take a while)
    if face.len() > 4096 {
        out.extend((1..face.len() - 1).map(|i| [face[0], face[i], face[i + 1]]));
        return;
    }
    let at = |i: usize| pos[face[i % face.len()] as usize];
    // (Newell's normal)
    let n = (0..face.len()).fold([0.0; 3], |n, i| add(n, cross(at(i), at(i + 1))));
    let bent = (0..face.len()).any(|i| dot(cross(sub(at(i + 1), at(i)), sub(at(i + 2), at(i + 1))), n) < 0.0);
    if !bent {
        out.extend((1..face.len() - 1).map(|i| [face[0], face[i], face[i + 1]]));
        return;
    }
    let u = unit(sub(at(1), at(0)));
    let v = unit(cross(n, u));
    let flat: Vec<[f32; 2]> = (0..face.len()).map(|i| [dot(at(i), u), dot(at(i), v)]).collect();
    out.extend(super::shapes::ears(&flat).into_iter().map(|t| t.map(|i| face[i as usize])));
}

pub fn read(b: &[u8], beside: &dyn Fn(&str) -> Option<Vec<u8>>) -> Result<Scene, String> {
    let text = String::from_utf8_lossy(b);
    let mut s = Scene::default();
    let (mut pos, mut color, mut uv, mut normals): (Vec<V3>, Vec<[f32; 4]>, Vec<[f32; 2]>, Vec<V3>) = Default::default();
    let mut names: HashMap<String, usize> = HashMap::new();
    let mut parts: HashMap<(String, Option<usize>), usize> = HashMap::new();
    let mut seen: Vec<HashMap<(u32, u32, u32), u32>> = Vec::new();
    let (mut object, mut material) = (String::new(), None);
    let mut now: Option<usize> = None;
    let mut face: Vec<u32> = Vec::new();
    // (a line may go on in the next one)
    let joined;
    let text = if text.contains("\\\n") || text.contains("\\\r\n") {
        joined = text.replace("\\\r\n", " ").replace("\\\n", " ");
        joined.as_str()
    } else {
        &text
    };
    for line in text.lines() {
        let mut it = line.split_ascii_whitespace();
        match it.next() {
            Some("v") => {
                pos.push(three(&mut it).ok_or("OBJ 里有读不懂的顶点")?);
                // (its colour after it, as MeshLab and ZBrush write)
                let more: Vec<f32> = it.filter_map(|x| x.parse().ok()).collect();
                if more.len() >= 3 {
                    color.resize(pos.len() - 1, [1.0; 4]);
                    let c = &more[more.len() - 3..];
                    color.push([linear(c[0]), linear(c[1]), linear(c[2]), 1.0]);
                }
            }
            Some("vt") => uv.push([num(it.next()).unwrap_or(0.0), 1.0 - num(it.next()).unwrap_or(0.0)]),
            Some("vn") => normals.push(three(&mut it).unwrap_or([0.0, 1.0, 0.0])),
            Some("o") => (object, now) = (line.trim_start()[1..].trim().to_owned(), None),
            Some("usemtl") => {
                let name = line.trim_start()[6..].trim();
                material = Some(*names.entry(name.to_owned()).or_insert_with(|| {
                    s.materials.push(Material { name: name.to_owned(), ..Material::default() });
                    s.materials.len() - 1
                }));
                now = None;
            }
            Some("mtllib") => {
                if let Some(b) = beside(line.trim_start()[6..].trim()) {
                    materials(&String::from_utf8_lossy(&b), &mut s, &mut names, beside);
                }
            }
            Some("f") => {
                let k = *now.get_or_insert_with(|| {
                    *parts.entry((object.clone(), material)).or_insert_with(|| {
                        s.parts.push(Part { name: object.clone(), material, ..Part::default() });
                        seen.push(HashMap::new());
                        s.parts.len() - 1
                    })
                });
                let (p, seen) = (&mut s.parts[k], &mut seen[k]);
                face.clear();
                for corner in it {
                    // (1 is the first; below 0: from the last one read)
                    let mut ids = corner.split('/').map(|x| x.parse::<i64>().unwrap_or(0));
                    let mut id = |n: usize| match ids.next().unwrap_or(0) {
                        0 => Ok(0),
                        i if i > 0 && i as usize <= n => Ok(i as u32),
                        i if i < 0 && (-i) as usize <= n => Ok((n as i64 + i + 1) as u32),
                        _ => Err("OBJ 的面指到了没有的顶点"),
                    };
                    let key = (id(pos.len())?, id(uv.len()).unwrap_or(0), id(normals.len()).unwrap_or(0));
                    if key.0 == 0 {
                        return Err("OBJ 里有读不懂的面".into());
                    }
                    let at = *seen.entry(key).or_insert_with(|| {
                        p.pos.push(pos[key.0 as usize - 1]);
                        // (what only some corners have: as if none had)
                        if key.1 > 0 {
                            p.uv.resize(p.pos.len() - 1, [0.0; 2]);
                            p.uv.push(uv[key.1 as usize - 1]);
                        }
                        if key.2 > 0 {
                            p.normals.push(unit(normals[key.2 as usize - 1]));
                        }
                        if let Some(c) = color.get(key.0 as usize - 1) {
                            p.colors.push(*c);
                        }
                        p.pos.len() as u32 - 1
                    });
                    face.push(at);
                }
                if face.len() >= 3 {
                    cut(&face, &p.pos, &mut p.tris);
                }
            }
            _ => {}
        }
    }
    for p in &mut s.parts {
        if !p.uv.is_empty() {
            p.uv.resize(p.pos.len(), [0.0; 2]);
        }
    }
    Ok(s)
}

/// A map's file, after its options (`-bm 0.5 -s 1 1 1 name.png`).
fn map_file(rest: &str) -> &str {
    let mut at = rest.trim();
    while let Some(o) = at.strip_prefix('-') {
        let mut o = o.split_once(char::is_whitespace).map_or("", |(_, r)| r).trim_start();
        // (what an option takes: numbers, `on`, `off`, or a channel's letter)
        while let Some((w, r)) = o.split_once(char::is_whitespace) {
            if w.parse::<f32>().is_err() && !["on", "off", "r", "g", "b", "m", "l", "z"].contains(&w) {
                break;
            }
            o = r.trim_start();
        }
        at = o;
    }
    at
}

fn materials(text: &str, s: &mut Scene, names: &mut HashMap<String, usize>, beside: &dyn Fn(&str) -> Option<Vec<u8>>) {
    let mut files: HashMap<String, usize> = HashMap::new();
    let mut now = None;
    // (roughness and metal pictures apart: glTF has them in one)
    let mut gray: HashMap<usize, [Option<usize>; 2]> = HashMap::new();
    for line in text.lines() {
        let line = line.trim();
        let (key, rest) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
        if key == "newmtl" {
            now = Some(*names.entry(rest.trim().to_owned()).or_insert_with(|| {
                s.materials.push(Material { name: rest.trim().to_owned(), ..Material::default() });
                s.materials.len() - 1
            }));
            continue;
        }
        let Some(i) = now else { continue };
        let first = num(rest.split_ascii_whitespace().next());
        let mut tex = |s: &mut Scene| -> Option<usize> {
            let file = map_file(rest);
            if let Some(i) = files.get(file) {
                return Some(*i);
            }
            let i = s.put(Tex::of(file.rsplit(['/', '\\']).next().unwrap_or(file), beside(file)?));
            files.insert(file.to_owned(), i);
            Some(i)
        };
        match key {
            "Kd" => {
                if let Some(c) = three(&mut rest.split_ascii_whitespace()) {
                    let m = &mut s.materials[i];
                    m.base = [c[0], c[1], c[2], m.base[3]];
                }
            }
            "Ke" => s.materials[i].glow = three(&mut rest.split_ascii_whitespace()).unwrap_or([0.0; 3]),
            "Ns" => s.materials[i].roughness = (1.0 - (first.unwrap_or(0.0) / 1000.0).clamp(0.0, 1.0).sqrt()).clamp(0.05, 1.0),
            "Pr" => s.materials[i].roughness = first.unwrap_or(1.0),
            "Pm" => s.materials[i].metallic = first.unwrap_or(0.0),
            "d" => s.materials[i].base[3] = first.unwrap_or(1.0),
            "Tr" => s.materials[i].base[3] = 1.0 - first.unwrap_or(0.0),
            "map_Kd" => s.materials[i].base_tex = tex(s),
            "map_Ke" => s.materials[i].glow_tex = tex(s),
            "norm" | "map_Kn" => s.materials[i].normal_tex = tex(s),
            "map_Pr" => gray.entry(i).or_default()[0] = tex(s),
            "map_Pm" => gray.entry(i).or_default()[1] = tex(s),
            _ => {}
        }
    }
    for m in &mut s.materials {
        // (black with a picture: exporters that mean only the picture)
        if m.base_tex.is_some() && m.base[..3] == [0.0; 3] {
            (m.base[0], m.base[1], m.base[2]) = (1.0, 1.0, 1.0);
        }
        if m.base[3] < 1.0 {
            m.alpha = Alpha::Blend;
        }
        if m.glow_tex.is_some() && m.glow == [0.0; 3] {
            m.glow = [1.0; 3];
        }
    }
    for (i, [rough, metal]) in gray {
        let at = |t: Option<usize>| t.and_then(|t| s.images[t].image().ok().cloned());
        let (rough, metal) = (at(rough), at(metal));
        let Some((w, h)) = rough.as_ref().or(metal.as_ref()).map(|p| p.dimensions()) else { continue };
        let get = |p: &Option<image::RgbaImage>, x: u32, y: u32| p.as_ref().map(|p| p.get_pixel(x * p.width() / w, y * p.height() / h)[0]);
        let both = image::RgbaImage::from_fn(w, h, |x, y| image::Rgba([255, get(&rough, x, y).unwrap_or(255), get(&metal, x, y).unwrap_or(255), 255]));
        s.materials[i].metal_tex = Some(s.put(Tex::png("metallic_roughness", &both)));
        let m = &mut s.materials[i];
        // (the picture's values are the values)
        if rough.is_some() {
            m.roughness = 1.0;
        }
        if metal.is_some() {
            m.metallic = 1.0;
        }
    }
}

/// The files of a scene as OBJ: `<stem>.obj`, `<stem>.mtl` and its pictures.
pub fn write(s: &Scene, stem: &str) -> Vec<(String, Vec<u8>)> {
    use std::fmt::Write;
    let (mut o, mut m) = (String::from("# Korat\n"), String::from("# Korat\n"));
    let mut files: Vec<(String, Vec<u8>)> = Vec::new();
    let mut file = |tag: &str, i: usize, ext: &str, bytes: Vec<u8>| -> String {
        let name = format!("{stem}_{tag}_{i}.{ext}");
        if !files.iter().any(|(n, _)| *n == name) {
            files.push((name.clone(), bytes));
        }
        name
    };
    for (i, x) in s.materials.iter().enumerate() {
        let name = material_name(s, i);
        let _ = writeln!(m, "\nnewmtl {name}\nKd {} {} {}\nPr {}\nPm {}\nd {}", x.base[0], x.base[1], x.base[2], x.roughness, x.metallic, x.base[3]);
        if x.glow != [0.0; 3] {
            let _ = writeln!(m, "Ke {} {} {}", x.glow[0], x.glow[1], x.glow[2]);
        }
        for (key, tag, t) in [("map_Kd", "color", x.base_tex), ("norm", "normal", x.normal_tex), ("map_Ke", "glow", x.glow_tex)] {
            if let Some(t) = t {
                let tex = &s.images[t];
                let _ = writeln!(m, "{key} {}", file(tag, t, tex.kind().1, tex.bytes.clone()));
            }
        }
        if let Some((t, px)) = x.metal_tex.and_then(|t| Some((t, s.images[t].image().ok()?))) {
            for (key, tag, c) in [("map_Pr", "roughness", 1), ("map_Pm", "metallic", 2)] {
                let one = image::RgbaImage::from_fn(px.width(), px.height(), |a, b| {
                    let v = px.get_pixel(a, b)[c];
                    image::Rgba([v, v, v, 255])
                });
                let _ = writeln!(m, "{key} {}", file(tag, t, "png", Tex::png("", &one).bytes));
            }
        }
    }
    if !s.materials.is_empty() {
        let _ = writeln!(o, "mtllib {stem}.mtl");
    }
    let (mut v, mut vt, mut vn) = (1, 1, 1);
    for (k, p) in s.parts.iter().enumerate() {
        let name = if p.name.trim().is_empty() { format!("part_{}", k + 1) } else { p.name.replace(['\n', '\r'], " ") };
        let _ = writeln!(o, "o {name}");
        for (i, x) in p.pos.iter().enumerate() {
            let _ = match p.colors.get(i) {
                Some(c) => writeln!(o, "v {} {} {} {} {} {}", x[0], x[1], x[2], screen(c[0]), screen(c[1]), screen(c[2])),
                None => writeln!(o, "v {} {} {}", x[0], x[1], x[2]),
            };
        }
        for t in &p.uv {
            let _ = writeln!(o, "vt {} {}", t[0], 1.0 - t[1]);
        }
        for n in &p.normals {
            let _ = writeln!(o, "vn {} {} {}", n[0], n[1], n[2]);
        }
        if let Some(i) = p.material {
            let _ = writeln!(o, "usemtl {}", material_name(s, i));
        }
        for t in &p.tris {
            o.push('f');
            for i in t {
                let _ = match (p.uv.is_empty(), p.normals.is_empty()) {
                    (false, false) => write!(o, " {}/{}/{}", v + i, vt + i, vn + i),
                    (false, true) => write!(o, " {}/{}", v + i, vt + i),
                    (true, false) => write!(o, " {}//{}", v + i, vn + i),
                    (true, true) => write!(o, " {}", v + i),
                };
            }
            o.push('\n');
        }
        v += p.pos.len() as u32;
        vt += p.uv.len() as u32;
        vn += p.normals.len() as u32;
    }
    if !s.materials.is_empty() {
        files.insert(0, (format!("{stem}.mtl"), m.into_bytes()));
    }
    files.insert(0, (format!("{stem}.obj"), o.into_bytes()));
    files
}

/// A material's name in an MTL: one word, no two the same.
fn material_name(s: &Scene, i: usize) -> String {
    let clean = |m: &Material| m.name.split_whitespace().collect::<Vec<_>>().join("_");
    let name = clean(&s.materials[i]);
    if name.is_empty() || s.materials.iter().enumerate().any(|(k, m)| k != i && clean(m) == name) { format!("{}_{i}", if name.is_empty() { "material" } else { &name }) } else { name }
}

pub fn read_off(b: &[u8]) -> Result<Scene, String> {
    let text = String::from_utf8_lossy(b);
    let mut words = text.lines().map(|l| l.split('#').next().unwrap_or("")).flat_map(str::split_ascii_whitespace).peekable();
    let head = words.peek().copied().unwrap_or_default();
    // ("OFF", or "OFF" run into the first number, as some files have it; COFF: a colour a vertex)
    let colored = head.starts_with('C');
    let bad = "OFF 读不懂";
    let stuck = head.trim_start_matches('C').strip_prefix("OFF").map(str::to_owned);
    if stuck.is_some() {
        words.next();
    }
    let mut all = stuck.into_iter().filter(|s| !s.is_empty()).chain(words.map(str::to_owned)).map(|w| w.parse::<f64>().ok());
    let mut next = || all.next().flatten().ok_or(bad);
    let (n, f, _) = (next()? as usize, next()? as usize, next()?);
    let mut p = Part::default();
    for _ in 0..n {
        p.pos.push([next()? as f32, next()? as f32, next()? as f32]);
        if colored {
            let c = [next()?, next()?, next()?, next()?].map(|v| v as f32);
            let c = if c.iter().any(|v| *v > 1.0) { c.map(|v| v / 255.0) } else { c };
            p.colors.push([linear(c[0]), linear(c[1]), linear(c[2]), c[3]]);
        }
    }
    drop(next);
    // (a face's own colour may follow it on its line: faces are read line by line)
    let mut left = f;
    let mut skip = n;
    let mut lines = text.lines().map(|l| l.split('#').next().unwrap_or("").trim()).filter(|l| !l.is_empty()).peekable();
    // (past the head and the vertices)
    let first = lines.next().unwrap_or_default();
    if first.trim_start_matches('C') == "OFF" {
        lines.next();
    }
    for l in lines {
        if skip > 0 {
            skip -= 1;
            continue;
        }
        if left == 0 {
            break;
        }
        left -= 1;
        let mut it = l.split_ascii_whitespace().map(|w| w.parse::<u32>());
        let k = it.next().and_then(Result::ok).ok_or(bad)? as usize;
        let ids: Vec<u32> = it.take(k).filter_map(Result::ok).filter(|i| (*i as usize) < n).collect();
        if ids.len() != k {
            return Err(bad.into());
        }
        if k >= 3 {
            cut(&ids, &p.pos, &mut p.tris);
        }
    }
    Ok(Scene::of(p))
}
