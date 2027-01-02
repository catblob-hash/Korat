//! A 3D model as a plugin has it: numbers in lists, a mesh and what moves it. What one gives is copied out of its memory list by list, each as long as
//! it says it is and no longer; what the numbers mean together (a face of vertices there are) is looked at by who writes the file, which is Korat.

use crate::Pixels;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mesh {
    pub parts: Vec<Part>,
    pub materials: Vec<Material>,
}

/// Triangles of one material. `normals`, `uv` and `colors` have one a vertex, or none at all.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Part {
    pub name: String,
    pub material: u32,
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uv: Vec<[f32; 2]>,
    pub colors: Vec<[f32; 4]>,
    pub faces: Vec<[u32; 3]>,
}

/// The names of a material's pictures, as they cross over.
pub const MAPS: [&str; 5] = ["texture", "normal_map", "metallic_roughness", "emission_map", "occlusion"];

#[derive(Clone, Debug, PartialEq)]
pub struct Material {
    pub name: String,
    pub tint: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub emission: [f32; 3],
    /// Not there where its opacity is under this.
    pub cutoff: Option<f32>,
    pub blend: bool,
    pub both_sides: bool,
    /// Those of [`MAPS`].
    pub maps: [Option<Pixels>; 5],
}

impl Default for Material {
    fn default() -> Material {
        Material { name: String::new(), tint: [1.0; 4], metallic: 0.0, roughness: 0.8, emission: [0.0; 3], cutoff: None, blend: false, both_sides: true, maps: Default::default() }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Rig {
    pub bones: Vec<Bone>,
    pub skins: Vec<Skin>,
    /// How each part of the mesh hangs (none: nothing moves it).
    pub parts: Vec<Option<Weights>>,
    pub animations: Vec<Animation>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Bone {
    pub name: String,
    pub parent: Option<u32>,
    pub translation: [f32; 3],
    pub rotation: [f32; 4],
    pub scale: [f32; 3],
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Skin {
    pub bones: Vec<u32>,
    /// What brings a vertex into each bone's own space (column by column).
    pub inverse_bind: Vec<[f32; 16]>,
}

/// Those of vertex `i`: `starts[i]..starts[i + 1]` of `bones` (their numbers in the skin) and of `weights`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Weights {
    pub skin: u32,
    pub starts: Vec<u32>,
    pub bones: Vec<u32>,
    pub weights: Vec<f32>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Animation {
    pub name: String,
    pub tracks: Vec<Track>,
}

/// What a track moves, and how it goes from one key to the next, as they cross over.
pub const WHAT: [&str; 3] = ["translation", "rotation", "scale"];
pub const WAY: [&str; 3] = ["step", "linear", "cubic"];

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Track {
    pub bone: u32,
    /// Of [`WHAT`].
    pub what: u8,
    /// Of [`WAY`].
    pub way: u8,
    pub times: Vec<f32>,
    /// One a key; of a cubic one three: the slope before it, itself, the slope behind it.
    pub values: Vec<[f32; 4]>,
}

#[cfg(feature = "run")]
pub(crate) mod cross {
    use serde_json::{Value as Json, json};

    use super::*;
    use crate::pure;

    /// Bytes into the plugin's memory, and where they are; bytes out of it, as many as there are said to be.
    pub trait Memory {
        fn put(&mut self, b: &[u8]) -> Result<u64, String>;
        fn get(&mut self, at: u64, len: u64) -> Result<&[u8], String>;
    }

    fn raw<const N: usize>(v: &[[f32; N]]) -> Vec<u8> {
        v.iter().flatten().flat_map(|x| x.to_le_bytes()).collect()
    }
    fn whole<const N: usize>(v: &[[u32; N]]) -> Vec<u8> {
        v.iter().flatten().flat_map(|x| x.to_le_bytes()).collect()
    }
    fn ones<T: Copy>(v: &[T]) -> &[[T; 1]] {
        // SAFETY: a list of one is as large as what is in it, and lies as it does.
        unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), v.len()) }
    }

    fn list(m: &mut dyn Memory, b: Vec<u8>, count: usize) -> Result<Json, String> {
        Ok(json!([m.put(&b)?, count]))
    }

    fn picture(m: &mut dyn Memory, p: &Option<Pixels>) -> Result<Json, String> {
        let Some(p) = p else { return Ok(Json::Null) };
        if pure::picture(p.w.into(), p.h.into(), 4) != Some(p.px.len() as u64) {
            return Err("a picture that is none".into());
        }
        Ok(json!({"image": [p.w, p.h], "ptr": m.put(&p.px)?, "len": p.px.len()}))
    }

    pub fn mesh(m: &mut dyn Memory, x: &Mesh) -> Result<Json, String> {
        let mut materials = Vec::new();
        for a in &x.materials {
            let mut o = json!({"name": a.name, "tint": a.tint, "metallic": a.metallic, "roughness": a.roughness, "emission": a.emission, "cutoff": a.cutoff, "blend": a.blend, "both_sides": a.both_sides});
            for (k, p) in MAPS.iter().zip(&a.maps) {
                o[*k] = picture(m, p)?;
            }
            materials.push(o);
        }
        let mut parts = Vec::new();
        for p in &x.parts {
            parts.push(json!({
                "name": p.name, "material": p.material, "positions": list(m, raw(&p.positions), p.positions.len())?, "normals": list(m, raw(&p.normals), p.normals.len())?,
                "uv": list(m, raw(&p.uv), p.uv.len())?, "colors": list(m, raw(&p.colors), p.colors.len())?, "faces": list(m, whole(&p.faces), p.faces.len())?,
            }));
        }
        Ok(json!({"mesh": {"materials": materials, "parts": parts}}))
    }

    pub fn rig(m: &mut dyn Memory, x: &Rig) -> Result<Json, String> {
        let bones: Vec<Json> = x.bones.iter().map(|b| json!({"name": b.name, "parent": b.parent, "translation": b.translation, "rotation": b.rotation, "scale": b.scale})).collect();
        let mut skins = Vec::new();
        for s in &x.skins {
            skins.push(json!({"bones": s.bones, "inverse_bind": list(m, raw(&s.inverse_bind), s.inverse_bind.len())?}));
        }
        let mut parts = Vec::new();
        for p in &x.parts {
            parts.push(match p {
                None => Json::Null,
                Some(w) => json!({"skin": w.skin, "starts": list(m, whole(ones(&w.starts)), w.starts.len())?, "bones": list(m, whole(ones(&w.bones)), w.bones.len())?, "weights": list(m, raw(ones(&w.weights)), w.weights.len())?}),
            });
        }
        let mut animations = Vec::new();
        for a in &x.animations {
            let mut tracks = Vec::new();
            for t in &a.tracks {
                tracks.push(json!({
                    "bone": t.bone, "what": WHAT[usize::from(t.what).min(2)], "way": WAY[usize::from(t.way).min(2)], "times": list(m, raw(ones(&t.times)), t.times.len())?, "values": list(m, raw(&t.values), t.values.len())?,
                }));
            }
            animations.push(json!({"name": a.name, "tracks": tracks}));
        }
        Ok(json!({"rig": {"bones": bones, "skins": skins, "parts": parts, "animations": animations}}))
    }

    // ---- and out again: every list's length is worked out here from how many it says there are, and looked for in the memory there is

    const BAD: &str = "a 3D model that is none";

    fn four<'a>(m: &'a mut dyn Memory, v: &Json, wide: usize) -> Result<&'a [u8], String> {
        if v.is_null() {
            return Ok(&[]);
        }
        let (at, count) = (v[0].as_u64().ok_or(BAD)?, v[1].as_u64().ok_or(BAD)?);
        if count == 0 {
            return Ok(&[]);
        }
        m.get(at, pure::list(count, wide as u64).ok_or(BAD)?)
    }
    /// (what is no number is 0, as in a sound)
    fn finite(x: f32) -> f32 {
        if x.is_finite() { x } else { 0.0 }
    }
    fn floats<const N: usize>(m: &mut dyn Memory, v: &Json) -> Result<Vec<[f32; N]>, String> {
        Ok(four(m, v, N)?.chunks_exact(4 * N).map(|c| std::array::from_fn(|i| finite(f32::from_le_bytes([c[4 * i], c[4 * i + 1], c[4 * i + 2], c[4 * i + 3]])))).collect())
    }
    fn wholes<const N: usize>(m: &mut dyn Memory, v: &Json) -> Result<Vec<[u32; N]>, String> {
        Ok(four(m, v, N)?.chunks_exact(4 * N).map(|c| std::array::from_fn(|i| u32::from_le_bytes([c[4 * i], c[4 * i + 1], c[4 * i + 2], c[4 * i + 3]]))).collect())
    }
    fn some<const N: usize>(v: &Json, or: [f32; N]) -> [f32; N] {
        std::array::from_fn(|i| v[i].as_f64().map_or(or[i], |x| finite(x as f32)))
    }
    fn one(v: &Json, or: f32) -> f32 {
        v.as_f64().map_or(or, |x| finite(x as f32))
    }
    fn at(v: &Json) -> Result<u32, String> {
        v.as_u64().and_then(|x| u32::try_from(x).ok()).ok_or_else(|| BAD.into())
    }
    fn name(v: &Json) -> String {
        pure::text(v.as_str().unwrap_or("")).chars().filter(|c| !matches!(c, '\n' | '\t')).take(200).collect()
    }
    fn each<'a>(v: &'a Json) -> impl Iterator<Item = &'a Json> {
        v.as_array().into_iter().flatten()
    }

    fn picture_of(m: &mut dyn Memory, v: &Json) -> Result<Option<Pixels>, String> {
        if v.is_null() {
            return Ok(None);
        }
        let (w, h) = (v["image"][0].as_u64().ok_or(BAD)?, v["image"][1].as_u64().ok_or(BAD)?);
        let len = pure::picture(w, h, 4).filter(|n| v["len"].as_u64() == Some(*n)).ok_or(BAD)?;
        Ok(Some(Pixels { w: w as u32, h: h as u32, px: m.get(v["ptr"].as_u64().ok_or(BAD)?, len)?.to_vec().into() }))
    }

    pub fn mesh_of(m: &mut dyn Memory, v: &Json) -> Result<Mesh, String> {
        let mut out = Mesh::default();
        for a in each(&v["materials"]) {
            let d = Material::default();
            let mut maps: [Option<Pixels>; 5] = Default::default();
            for (k, to) in MAPS.iter().zip(&mut maps) {
                *to = picture_of(m, &a[*k])?;
            }
            out.materials.push(Material {
                name: name(&a["name"]),
                tint: some(&a["tint"], d.tint),
                metallic: one(&a["metallic"], d.metallic),
                roughness: one(&a["roughness"], d.roughness),
                emission: some(&a["emission"], d.emission),
                cutoff: a["cutoff"].as_f64().map(|x| finite(x as f32)),
                blend: a["blend"] == true,
                both_sides: a["both_sides"] != false,
                maps,
            });
        }
        for p in each(&v["parts"]) {
            out.parts.push(Part { name: name(&p["name"]), material: at(&p["material"])?, positions: floats(m, &p["positions"])?, normals: floats(m, &p["normals"])?, uv: floats(m, &p["uv"])?, colors: floats(m, &p["colors"])?, faces: wholes(m, &p["faces"])? });
        }
        Ok(out)
    }

    pub fn rig_of(m: &mut dyn Memory, v: &Json) -> Result<Rig, String> {
        let mut out = Rig::default();
        for b in each(&v["bones"]) {
            let parent = if b["parent"].is_null() { None } else { Some(at(&b["parent"])?) };
            out.bones.push(Bone { name: name(&b["name"]), parent, translation: some(&b["translation"], [0.0; 3]), rotation: some(&b["rotation"], [0.0, 0.0, 0.0, 1.0]), scale: some(&b["scale"], [1.0; 3]) });
        }
        for s in each(&v["skins"]) {
            out.skins.push(Skin { bones: each(&s["bones"]).map(at).collect::<Result<_, _>>()?, inverse_bind: floats(m, &s["inverse_bind"])? });
        }
        for p in each(&v["parts"]) {
            out.parts.push(if p.is_null() { None } else { Some(Weights { skin: at(&p["skin"])?, starts: wholes::<1>(m, &p["starts"])?.concat(), bones: wholes::<1>(m, &p["bones"])?.concat(), weights: floats::<1>(m, &p["weights"])?.concat() }) });
        }
        let which = |v: &Json, of: [&str; 3]| of.iter().position(|x| v == x).map(|k| k as u8).ok_or_else(|| BAD.to_owned());
        for a in each(&v["animations"]) {
            let mut made = Animation { name: name(&a["name"]), tracks: Vec::new() };
            for t in each(&a["tracks"]) {
                made.tracks.push(Track { bone: at(&t["bone"])?, what: which(&t["what"], WHAT)?, way: which(&t["way"], WAY)?, times: floats::<1>(m, &t["times"])?.concat(), values: floats(m, &t["values"])? });
            }
            out.animations.push(made);
        }
        Ok(out)
    }
}
