//! A 3D model as a node has it: a mesh, and what moves it. Its textures and normal maps are pictures on inputs and outputs of their own, one a material,
//! in the order of the materials. Metres, right-handed, Y up, the front towards +Z (glTF's way).

use crate::Image;

/// The vertices and faces of a model, and its materials without their textures. (One that comes whole, from a program or from a request somebody
/// wrote, has its textures and normal maps still: in the materials.)
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mesh {
    pub parts: Vec<Part>,
    pub materials: Vec<Material>,
}

/// Triangles of one material. `normals`, `uv` and `colors` have an entry for each of `positions`, or none at all.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Part {
    pub name: String,
    /// Which of the mesh's materials.
    pub material: usize,
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    /// Where in the picture each vertex is: (0, 0) its upper left corner.
    pub uv: Vec<[f32; 2]>,
    /// (linear)
    pub colors: Vec<[f32; 4]>,
    /// Three vertices each, counterclockwise as they are seen from outside.
    pub faces: Vec<[u32; 3]>,
}

/// glTF's metallic-roughness material. What colour it is its texture says, which is a picture of its own: [`Image::plain`] for one that has no picture.
#[derive(Clone, Debug, PartialEq)]
pub struct Material {
    pub name: String,
    /// What its texture is multiplied by (linear).
    pub tint: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    /// The light it gives off (linear).
    pub emission: [f32; 3],
    /// It is not there where its opacity is under this.
    pub cutoff: Option<f32>,
    /// What is behind it shows through where its opacity says so.
    pub blend: bool,
    pub both_sides: bool,
    pub texture: Option<Image>,
    pub normal_map: Option<Image>,
    /// (roughness in green, metallic in blue)
    pub metallic_roughness: Option<Image>,
    pub emission_map: Option<Image>,
    pub occlusion: Option<Image>,
}

impl Default for Material {
    fn default() -> Material {
        Material { name: String::new(), tint: [1.0; 4], metallic: 0.0, roughness: 0.8, emission: [0.0; 3], cutoff: None, blend: false, both_sides: true, texture: None, normal_map: None, metallic_roughness: None, emission_map: None, occlusion: None }
    }
}

/// What moves a mesh: a skeleton, how the mesh's vertices hang from it, and its animations. It is of one mesh: the one the node gives with it, or the
/// one it got.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Rig {
    /// Each after the one it hangs from.
    pub bones: Vec<Bone>,
    pub skins: Vec<Skin>,
    /// For each part of the mesh (none: nothing moves it).
    pub parts: Vec<Option<Weights>>,
    pub animations: Vec<Animation>,
}

/// A bone as it stands in the one it hangs from.
#[derive(Clone, Debug, PartialEq)]
pub struct Bone {
    pub name: String,
    pub parent: Option<usize>,
    pub translation: [f32; 3],
    /// A quaternion: x, y, z, w.
    pub rotation: [f32; 4],
    pub scale: [f32; 3],
}

impl Default for Bone {
    fn default() -> Bone {
        Bone { name: String::new(), parent: None, translation: [0.0; 3], rotation: [0.0, 0.0, 0.0, 1.0], scale: [1.0; 3] }
    }
}

/// Bones that pull at a part together.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Skin {
    pub bones: Vec<usize>,
    /// For each of them, what brings a vertex of the mesh into its own space: a matrix, column by column.
    pub inverse_bind: Vec<[f32; 16]>,
}

/// How a part hangs from a skin's bones: vertex `i` by those of `starts[i]..starts[i + 1]` in `bones` (numbers in the skin) and `weights`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Weights {
    pub skin: usize,
    pub starts: Vec<u32>,
    pub bones: Vec<u32>,
    pub weights: Vec<f32>,
}

impl Weights {
    /// Of what pulls at each vertex: a bone's number in the skin, and how much.
    pub fn of<I: IntoIterator<Item = (u32, f32)>>(skin: usize, vertices: impl IntoIterator<Item = I>) -> Weights {
        let mut w = Weights { skin, starts: vec![0], ..Weights::default() };
        for v in vertices {
            v.into_iter().for_each(|(b, much)| (w.bones.push(b), w.weights.push(much)).0);
            w.starts.push(w.bones.len() as u32);
        }
        w
    }
    /// What pulls at a vertex.
    pub fn at(&self, vertex: usize) -> impl Iterator<Item = (u32, f32)> + '_ {
        let r = self.starts[vertex] as usize..self.starts[vertex + 1] as usize;
        self.bones[r.clone()].iter().copied().zip(self.weights[r].iter().copied())
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Animation {
    pub name: String,
    pub tracks: Vec<Track>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum What {
    #[default]
    Translation,
    Rotation,
    Scale,
}

/// How it goes from one key to the next.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Way {
    Step,
    #[default]
    Linear,
    /// Three values a key: the slope before it, itself, the slope behind it.
    Cubic,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Track {
    pub bone: usize,
    pub what: What,
    pub way: Way,
    /// In seconds.
    pub times: Vec<f32>,
    /// (a translation and a scale have three numbers, the fourth is nothing)
    pub values: Vec<[f32; 4]>,
}

/// How it lies between the sandbox and Korat (`plugins/host/src/solid.rs` is the other side): lists as `[where, how many]`.
#[cfg(target_arch = "wasm32")]
pub(crate) mod cross {
    use super::*;
    use crate::{Json, json};

    fn list<T>(v: &[T]) -> Json {
        json!([v.as_ptr() as usize, v.len()])
    }
    /// SAFETY: a list Korat put into memory it asked for here, of things of four-byte numbers.
    unsafe fn taken<T>(v: &Json) -> Vec<T> {
        let (at, n) = (v[0].as_u64().unwrap_or(0) as usize, v[1].as_u64().unwrap_or(0) as usize);
        if n == 0 { Vec::new() } else { unsafe { Vec::from_raw_parts(at as *mut T, n, n) } }
    }
    fn picture(p: &Option<Image>) -> Json {
        p.as_ref().map_or(Json::Null, |p| json!({"image": [p.width, p.height], "ptr": p.pixels.as_ptr() as usize, "len": p.pixels.len()}))
    }
    fn picture_of(v: &Json) -> Option<Image> {
        let (w, h, at, n) = (v["image"][0].as_u64()? as usize, v["image"][1].as_u64()? as usize, v["ptr"].as_u64()? as usize, v["len"].as_u64()? as usize);
        // (Korat asked for it as a list of four-byte numbers: copied, so that it goes back as it came)
        let px = unsafe { std::slice::from_raw_parts(at as *const u8, n) }.to_vec();
        unsafe { std::alloc::dealloc(at as *mut u8, std::alloc::Layout::from_size_align(n.max(1), 4).ok()?) };
        Some(Image { width: w, height: h, pixels: px })
    }
    fn some<const N: usize>(v: &Json, or: [f32; N]) -> [f32; N] {
        std::array::from_fn(|i| v[i].as_f64().map_or(or[i], |x| x as f32))
    }
    fn name(v: &Json) -> String {
        v["name"].as_str().unwrap_or("").to_owned()
    }
    fn at(v: &Json) -> usize {
        v.as_u64().unwrap_or(0) as usize
    }
    fn each(v: &Json) -> impl Iterator<Item = &Json> {
        v.as_array().into_iter().flatten()
    }

    pub fn mesh(x: &Mesh) -> Json {
        let materials: Vec<Json> = x.materials.iter().map(|m| {
            json!({
                "name": m.name, "tint": m.tint, "metallic": m.metallic, "roughness": m.roughness, "emission": m.emission, "cutoff": m.cutoff, "blend": m.blend, "both_sides": m.both_sides,
                "texture": picture(&m.texture), "normal_map": picture(&m.normal_map), "metallic_roughness": picture(&m.metallic_roughness), "emission_map": picture(&m.emission_map), "occlusion": picture(&m.occlusion),
            })
        }).collect();
        let parts: Vec<Json> = x.parts.iter().map(|p| {
            json!({"name": p.name, "material": p.material, "positions": list(&p.positions), "normals": list(&p.normals), "uv": list(&p.uv), "colors": list(&p.colors), "faces": list(&p.faces)})
        }).collect();
        json!({"mesh": {"materials": materials, "parts": parts}})
    }

    pub fn mesh_of(v: &Json) -> Mesh {
        let d = Material::default();
        let material = |m: &Json| Material {
            name: name(m), tint: some(&m["tint"], d.tint), metallic: m["metallic"].as_f64().unwrap_or(0.0) as f32, roughness: m["roughness"].as_f64().unwrap_or(0.8) as f32, emission: some(&m["emission"], d.emission),
            cutoff: m["cutoff"].as_f64().map(|x| x as f32), blend: m["blend"] == true, both_sides: m["both_sides"] != false,
            texture: picture_of(&m["texture"]), normal_map: picture_of(&m["normal_map"]), metallic_roughness: picture_of(&m["metallic_roughness"]), emission_map: picture_of(&m["emission_map"]), occlusion: picture_of(&m["occlusion"]),
        };
        let part = |p: &Json| unsafe { Part { name: name(p), material: at(&p["material"]), positions: taken(&p["positions"]), normals: taken(&p["normals"]), uv: taken(&p["uv"]), colors: taken(&p["colors"]), faces: taken(&p["faces"]) } };
        Mesh { materials: each(&v["materials"]).map(material).collect(), parts: each(&v["parts"]).map(part).collect() }
    }

    const WHAT: [(&str, What); 3] = [("translation", What::Translation), ("rotation", What::Rotation), ("scale", What::Scale)];
    const WAY: [(&str, Way); 3] = [("step", Way::Step), ("linear", Way::Linear), ("cubic", Way::Cubic)];

    pub fn rig(x: &Rig) -> Json {
        let bones: Vec<Json> = x.bones.iter().map(|b| json!({"name": b.name, "parent": b.parent, "translation": b.translation, "rotation": b.rotation, "scale": b.scale})).collect();
        let skins: Vec<Json> = x.skins.iter().map(|s| json!({"bones": s.bones, "inverse_bind": list(&s.inverse_bind)})).collect();
        let parts: Vec<Json> = x.parts.iter().map(|p| p.as_ref().map_or(Json::Null, |w| json!({"skin": w.skin, "starts": list(&w.starts), "bones": list(&w.bones), "weights": list(&w.weights)}))).collect();
        let track = |t: &Track| json!({"bone": t.bone, "what": WHAT.iter().find(|w| w.1 == t.what).map(|w| w.0), "way": WAY.iter().find(|w| w.1 == t.way).map(|w| w.0), "times": list(&t.times), "values": list(&t.values)});
        let animations: Vec<Json> = x.animations.iter().map(|a| json!({"name": a.name, "tracks": a.tracks.iter().map(track).collect::<Vec<_>>()})).collect();
        json!({"rig": {"bones": bones, "skins": skins, "parts": parts, "animations": animations}})
    }

    pub fn rig_of(v: &Json) -> Rig {
        let bone = |b: &Json| Bone { name: name(b), parent: b["parent"].as_u64().map(|p| p as usize), translation: some(&b["translation"], [0.0; 3]), rotation: some(&b["rotation"], [0.0, 0.0, 0.0, 1.0]), scale: some(&b["scale"], [1.0; 3]) };
        let skin = |s: &Json| Skin { bones: each(&s["bones"]).map(at).collect(), inverse_bind: unsafe { taken(&s["inverse_bind"]) } };
        let part = |p: &Json| (!p.is_null()).then(|| unsafe { Weights { skin: at(&p["skin"]), starts: taken(&p["starts"]), bones: taken(&p["bones"]), weights: taken(&p["weights"]) } });
        let track = |t: &Json| Track { bone: at(&t["bone"]), what: WHAT.iter().find(|w| t["what"] == w.0).map_or(What::default(), |w| w.1), way: WAY.iter().find(|w| t["way"] == w.0).map_or(Way::default(), |w| w.1), times: unsafe { taken(&t["times"]) }, values: unsafe { taken(&t["values"]) } };
        let animation = |a: &Json| Animation { name: name(a), tracks: each(&a["tracks"]).map(track).collect() };
        Rig { bones: each(&v["bones"]).map(bone).collect(), skins: each(&v["skins"]).map(skin).collect(), parts: each(&v["parts"]).map(part).collect(), animations: each(&v["animations"]).map(animation).collect() }
    }
}
