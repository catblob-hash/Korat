//! COLLADA (`.dae`): meshes in their places, colours and pictures (beside it). As it stands: bones and movements are not
//! read.

use std::collections::HashMap;
use std::sync::Arc;

use roxmltree::{Document, Node as Tag, ParsingOptions};

use super::math::*;
use super::obj::cut;
use super::rig::{Held, Node, Rig};
use super::{Alpha, Material, Part, Scene, Tex};

const BAD: &str = "DAE 坏了";

fn inner<'a, 'i>(t: Tag<'a, 'i>, name: &str) -> Option<Tag<'a, 'i>> {
    t.children().find(|c| c.tag_name().name() == name)
}
fn all<'a, 'i: 'a>(t: Tag<'a, 'i>, name: &'static str) -> impl Iterator<Item = Tag<'a, 'i>> {
    t.children().filter(move |c| c.tag_name().name() == name)
}
fn numbers<T: std::str::FromStr>(t: Tag) -> Vec<T> {
    t.children().filter_map(|c| c.text()).flat_map(str::split_ascii_whitespace).filter_map(|x| x.parse().ok()).collect()
}
/// What has this name, or (`one/two`) what has the second in what has the first.
fn found<'a, 'i>(ids: &HashMap<&str, Tag<'a, 'i>>, name: &str) -> Option<Tag<'a, 'i>> {
    ids.get(name).copied().or_else(|| {
        let (over, last) = name.rsplit_once('/')?;
        ids.get(over)?.descendants().find(|t| t.attribute("id") == Some(last) || t.attribute("sid") == Some(last))
    })
}
/// `#name`: the name.
fn named<'a>(t: Tag<'a, '_>, key: &str) -> &'a str {
    t.attribute(key).unwrap_or_default().trim_start_matches('#')
}

pub fn read(b: &[u8], beside: &dyn Fn(&str) -> Option<Vec<u8>>) -> Result<Scene, String> {
    let text = String::from_utf8_lossy(b);
    let doc = Document::parse_with_options(&text, ParsingOptions { allow_dtd: false, nodes_limit: 4_000_000 }).map_err(|_| BAD)?;
    // (some give an effect the name of its mesh: the first has it, and the effect is known as one besides)
    let mut ids: HashMap<&str, Tag> = HashMap::new();
    let mut effects: HashMap<&str, Tag> = HashMap::new();
    for t in doc.descendants() {
        let Some(id) = t.attribute("id") else { continue };
        ids.entry(id).or_insert(t);
        if t.tag_name().name() == "effect" {
            effects.insert(id, t);
        }
    }
    let root = doc.root_element();
    let asset = inner(root, "asset");
    let size = asset.and_then(|a| inner(a, "unit")).and_then(|u| u.attribute("meter")).and_then(|m| m.parse::<f32>().ok()).filter(|m| m.is_finite() && *m > 0.0).unwrap_or(1.0);
    let up = match asset.and_then(|a| inner(a, "up_axis")).and_then(|u| u.text()).map(str::trim) {
        Some("Z_UP") => about(0, -90.0),
        Some("X_UP") => about(2, 90.0),
        _ => ONE,
    };
    let mut out = Rig::default();
    out.nodes.push(Node { rest: times(&up, &scaled([size; 3])), there: true, ..Node::default() });
    let mut looks: HashMap<String, usize> = HashMap::new();
    let scene = doc.descendants().find(|t| t.tag_name().name() == "instance_visual_scene").and_then(|t| ids.get(named(t, "url")).copied()).or_else(|| doc.descendants().find(|t| t.tag_name().name() == "visual_scene")).ok_or(BAD)?;
    let mut todo: Vec<(Tag, usize, usize)> = all(scene, "node").map(|n| (n, 0, 0)).collect();
    todo.reverse();
    let mut corners = 0usize;
    while let Some((n, over, deep)) = todo.pop() {
        if deep > 64 || out.nodes.len() > 100_000 {
            return Err(BAD.into());
        }
        let mut m = ONE;
        for t in n.children() {
            let v: Vec<f32> = if ["matrix", "translate", "rotate", "scale"].contains(&t.tag_name().name()) { numbers(t) } else { continue };
            let one = match (t.tag_name().name(), v.as_slice()) {
                // (by rows)
                ("matrix", v) if v.len() == 16 => std::array::from_fn(|c| std::array::from_fn(|r| v[r * 4 + c])),
                ("translate", [x, y, z]) => moved([*x, *y, *z]),
                ("scale", [x, y, z]) => scaled([*x, *y, *z]),
                ("rotate", [x, y, z, a]) => {
                    let (sin, cos) = (a.to_radians() / 2.0).sin_cos();
                    let axis = mul(unit([*x, *y, *z]), sin);
                    turned([axis[0], axis[1], axis[2], cos])
                }
                _ => continue,
            };
            m = times(&m, &one);
        }
        out.nodes.push(Node { name: n.attribute("name").unwrap_or_default().to_owned(), up: Some(over), rest: m, there: true, ..Node::default() });
        let node = out.nodes.len() - 1;
        todo.extend(all(n, "node").map(|c| (c, node, deep + 1)));
        todo.extend(all(n, "instance_node").filter_map(|i| Some((*ids.get(named(i, "url"))?, node, deep + 1))));
        for i in n.children().filter(|c| matches!(c.tag_name().name(), "instance_geometry" | "instance_controller")) {
            let mut g = ids.get(named(i, "url")).copied();
            let mut own = ONE;
            // (a mesh with bones, as it was when they were put in)
            if let Some(skin) = g.and_then(|c| inner(c, "skin")) {
                g = ids.get(named(skin, "source")).copied();
                if let Some(v) = inner(skin, "bind_shape_matrix").map(numbers::<f32>).filter(|v| v.len() == 16) {
                    own = std::array::from_fn(|c| std::array::from_fn(|r| v[r * 4 + c]));
                }
            }
            let Some(mesh) = g.and_then(|g| inner(g, "mesh")) else { continue };
            let bound: HashMap<&str, &str> = i.descendants().filter(|t| t.tag_name().name() == "instance_material").map(|t| (t.attribute("symbol").unwrap_or_default(), named(t, "target"))).collect();
            for t in mesh.children().filter(|t| matches!(t.tag_name().name(), "triangles" | "polylist" | "polygons" | "tristrips" | "trifans")) {
                let mut part = part(t, &ids).ok_or(BAD)?;
                corners += part.pos.len();
                if corners > 100_000_000 {
                    return Err(BAD.into());
                }
                part.name = n.attribute("name").unwrap_or_default().to_owned();
                part.material = t.attribute("material").map(|s| bound.get(s).copied().unwrap_or(s)).and_then(|m| {
                    if let Some(k) = looks.get(m) {
                        return Some(*k);
                    }
                    let t = *ids.get(m)?;
                    let made = material(t, inner(t, "instance_effect").and_then(|e| effects.get(named(e, "url")).copied()), &ids, beside, &mut out);
                    looks.insert(m.to_owned(), made);
                    Some(made)
                });
                super::ops::place(&mut part, &own);
                out.held.push(Held { part, node, skin: None, from: Vec::new(), pulls: Vec::new() });
            }
        }
    }
    Ok(out.scene(None))
}

/// Faces of one material.
fn part(t: Tag, ids: &HashMap<&str, Tag>) -> Option<Part> {
    /// Numbers, how many make one, how many it has of them.
    type Source = (Vec<f32>, usize);
    let source = |id: &str| -> Option<Source> {
        let s = found(ids, id)?;
        let a = s.descendants().find(|t| t.tag_name().name() == "accessor")?;
        let stride = a.attribute("stride").and_then(|s| s.parse().ok()).unwrap_or(1usize).max(1);
        let from: usize = a.attribute("offset").and_then(|s| s.parse().ok()).unwrap_or(0);
        let v = numbers::<f32>(found(ids, named(a, "source")).or_else(|| inner(s, "float_array"))?);
        Some((v.get(from..)?.to_vec(), stride))
    };
    let (mut pos, mut normal, mut uv, mut tint): (Option<(Source, usize)>, Option<(Source, usize)>, Option<(Source, usize)>, Option<(Source, usize)>) = Default::default();
    let mut wide = 0;
    for i in all(t, "input") {
        let at: usize = i.attribute("offset").and_then(|o| o.parse().ok()).filter(|o| *o < 64)?;
        wide = wide.max(at + 1);
        let id = named(i, "source");
        match i.attribute("semantic")? {
            "VERTEX" => {
                for v in all(found(ids, id)?, "input") {
                    let s = source(named(v, "source"));
                    match v.attribute("semantic")? {
                        "POSITION" => pos = s.map(|s| (s, at)),
                        "NORMAL" => normal = s.map(|s| (s, at)),
                        "TEXCOORD" => uv = s.map(|s| (s, at)),
                        _ => {}
                    }
                }
            }
            "NORMAL" => normal = source(id).map(|s| (s, at)),
            "TEXCOORD" if uv.is_none() => uv = source(id).map(|s| (s, at)),
            "COLOR" => tint = source(id).map(|s| (s, at)),
            _ => {}
        }
    }
    let (pos, at) = pos?;
    let mut out = Part::default();
    let mut seen: HashMap<[u32; 4], u32> = HashMap::new();
    let mut corner = |c: &[usize], out: &mut Part| -> Option<u32> {
        let get = |s: &Source, i: usize| s.0.get(i.checked_mul(s.1)?..i.checked_mul(s.1)?.checked_add(s.1)?).map(|v| [v[0], v.get(1).copied().unwrap_or(0.0), v.get(2).copied().unwrap_or(0.0), v.get(3).copied().unwrap_or(1.0)]);
        let id = |s: &Option<(Source, usize)>| s.as_ref().map_or(0, |s| c[s.1] as u32);
        let p = get(&pos, c[at])?;
        Some(*seen.entry([c[at] as u32, id(&normal), id(&uv), id(&tint)]).or_insert_with(|| {
            out.pos.push([p[0], p[1], p[2]]);
            if let Some((s, at)) = &normal {
                let n = get(s, c[*at]).unwrap_or([0.0, 1.0, 0.0, 0.0]);
                out.normals.push([n[0], n[1], n[2]]);
            }
            if let Some((s, at)) = &uv {
                let v = get(s, c[*at]).unwrap_or_default();
                out.uv.push([v[0], 1.0 - v[1]]);
            }
            if let Some((s, at)) = &tint {
                out.colors.push(get(s, c[*at]).unwrap_or([1.0; 4]));
            }
            out.pos.len() as u32 - 1
        }))
    };
    let counts: Vec<usize> = inner(t, "vcount").map(numbers).unwrap_or_default();
    for p in all(t, "p").chain(all(t, "ph").filter_map(|h| inner(h, "p"))) {
        let v: Vec<usize> = numbers(p);
        let made: Vec<u32> = v.chunks_exact(wide).map(|c| corner(c, &mut out)).collect::<Option<_>>()?;
        match t.tag_name().name() {
            "triangles" => out.tris.extend(made.chunks_exact(3).map(|t| [t[0], t[1], t[2]])),
            "tristrips" => out.tris.extend(made.windows(3).enumerate().map(|(k, t)| if k % 2 == 0 { [t[0], t[1], t[2]] } else { [t[1], t[0], t[2]] })),
            "trifans" => out.tris.extend(made.windows(2).skip(1).map(|t| [made[0], t[0], t[1]])),
            "polygons" if made.len() >= 3 => cut(&made, &out.pos, &mut out.tris),
            _ => {
                let mut from = 0usize;
                for n in &counts {
                    let face = made.get(from..from.checked_add(*n)?)?;
                    from += n;
                    if face.len() >= 3 {
                        cut(face, &out.pos, &mut out.tris);
                    }
                }
            }
        }
    }
    Some(out)
}

fn material(t: Tag, effect: Option<Tag>, ids: &HashMap<&str, Tag>, beside: &dyn Fn(&str) -> Option<Vec<u8>>, out: &mut Rig) -> usize {
    let mut m = Material { name: t.attribute("name").or(t.attribute("id")).unwrap_or_default().to_owned(), ..Material::default() };
    if let Some(shade) = effect.and_then(|e| e.descendants().find(|t| matches!(t.tag_name().name(), "phong" | "lambert" | "blinn" | "constant"))) {
        let of = |k: &str| inner(shade, k);
        let color = |k: &str| of(k).and_then(|t| inner(t, "color")).map(numbers::<f32>).filter(|v| v.len() >= 3);
        // (a picture: through a sampler and a surface, both named by `sid`, to an image)
        let mut picture = |k: &str| -> Option<usize> {
            let mut name = of(k).and_then(|t| inner(t, "texture"))?.attribute("texture")?;
            for _ in 0..4 {
                let Some(p) = effect?.descendants().find(|t| t.tag_name().name() == "newparam" && t.attribute("sid") == Some(name)) else { break };
                name = p.descendants().find(|t| matches!(t.tag_name().name(), "source" | "init_from" | "instance_image")).map(|t| t.attribute("url").or(t.text()).unwrap_or_default().trim().trim_start_matches('#'))?;
            }
            let from = inner(*ids.get(name)?, "init_from")?;
            let file = inner(from, "ref").unwrap_or(from).text()?.trim().trim_start_matches("file://");
            let b = beside(file).or_else(|| beside(&file.replace("%20", " ")))?;
            out.images.push(Arc::new(Tex::of(file.rsplit(['/', '\\']).next().unwrap_or_default().rsplit_once('.').map_or(file, |(s, _)| s), b)));
            Some(out.images.len() - 1)
        };
        m.base_tex = picture("diffuse");
        if let Some(c) = color("diffuse") {
            m.base = [c[0], c[1], c[2], 1.0];
        }
        m.glow_tex = picture("emission");
        m.glow = if m.glow_tex.is_some() { [1.0; 3] } else { color("emission").map_or([0.0; 3], |c| [c[0], c[1], c[2]]) };
        let solid = of("transparency").and_then(|t| inner(t, "float")).map(numbers::<f32>).and_then(|v| v.first().copied()).unwrap_or(1.0);
        // (nought is written by some for a solid one)
        if solid > 0.0 && solid < 1.0 {
            (m.base[3], m.alpha) = (solid, Alpha::Blend);
        }
    }
    out.materials.push(m);
    out.materials.len() - 1
}
