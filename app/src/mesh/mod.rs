//! 3D files and what is done with them here: meshes (`gltf`, `obj`, `stl`, `ply`, `mf3`, and only read: `fbx`, `usd`,
//! `dae`, `max3`), with the bones that move them (`rig`), their work (`ops`, `simplify`), pictures of them (`raster`);
//! Gaussian splats (`splat`), motions (`motion`: `pose`, `vmd`) and MIDI (`midi`), which are drawn the same way. No window
//! and no GPU in it.
//!
//! A scene is in metres, right-handed, Y up, its front towards +Z (glTF's way). STL and 3MF are read and written the way
//! printers have them: millimetres, Z up. OBJ, PLY and OFF say neither, and are taken as they are.

pub mod bones;
pub mod dae;
pub mod fbx;
pub mod four;
pub mod gltf;
pub mod math;
pub mod max3;
pub mod meshopt;
pub mod mf3;
pub mod midi;
pub mod motion;
pub mod obj;
pub mod ops;
pub mod ply;
pub mod pose;
pub mod raster;
pub mod rig;
pub mod shapes;
pub mod simplify;
pub mod splat;
pub mod stl;
#[cfg(test)]
pub(crate) mod tests;
#[cfg(test)]
pub(crate) mod tests_kinds;
pub mod usd;
pub mod vmd;
pub mod zip;

use std::path::Path;
use std::sync::{Arc, OnceLock};

use image::RgbaImage;

pub use math::{Bounds, V3};
pub use raster::{Shade, View};

/// A picture a material uses: its file's bytes (written out again as they are), its pixels once something needs them.
#[derive(Default)]
pub struct Tex {
    pub name: String,
    pub bytes: Vec<u8>,
    px: OnceLock<Result<Vec<RgbaImage>, String>>,
}

impl Tex {
    pub fn of(name: &str, bytes: Vec<u8>) -> Tex {
        Tex { name: name.to_owned(), bytes, px: OnceLock::new() }
    }
    pub fn png(name: &str, img: &RgbaImage) -> Tex {
        let mut bytes = Vec::new();
        let opaque = img.pixels().all(|p| p[3] == 255);
        let to = image::codecs::png::PngEncoder::new(&mut bytes);
        let (w, h) = img.dimensions();
        // (writing into memory does not fail)
        let _ = if opaque {
            let rgb: Vec<u8> = img.pixels().flat_map(|p| [p[0], p[1], p[2]]).collect();
            image::ImageEncoder::write_image(to, &rgb, w, h, image::ExtendedColorType::Rgb8)
        } else {
            image::ImageEncoder::write_image(to, img.as_raw(), w, h, image::ExtendedColorType::Rgba8)
        };
        Tex::of(name, bytes)
    }
    /// Its type and its file's ending.
    pub fn kind(&self) -> (&'static str, &'static str) {
        match self.bytes.as_slice() {
            [0xFF, 0xD8, ..] => ("image/jpeg", "jpg"),
            [b'R', b'I', b'F', b'F', ..] => ("image/webp", "webp"),
            [0xAB, b'K', b'T', b'X', ..] => ("image/ktx2", "ktx2"),
            _ => ("image/png", "png"),
        }
    }
    /// The picture, then each half the size of the one before.
    pub fn sizes(&self) -> Result<&[RgbaImage], String> {
        let made = self.px.get_or_init(|| {
            let mut v = vec![crate::decode::decode(&self.bytes).map_err(|e| format!("贴图 {}：{e}", self.name))?];
            while let Some(last) = v.last().filter(|i| i.width() > 1 || i.height() > 1) {
                let next = raster::half(last);
                v.push(next);
            }
            Ok(v)
        });
        made.as_ref().map(Vec::as_slice).map_err(Clone::clone)
    }
    pub fn image(&self) -> Result<&RgbaImage, String> {
        self.sizes().map(|v| &v[0])
    }
}

/// How what is behind shows through a material.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Alpha {
    #[default]
    Solid,
    /// Not there where its alpha is under this.
    Cut(f32),
    Blend,
}

/// glTF's metallic-roughness material. Its colours are linear; its pictures are numbers of the scene's.
#[derive(Clone, Debug, PartialEq)]
pub struct Material {
    pub name: String,
    pub base: [f32; 4],
    pub base_tex: Option<usize>,
    pub normal_tex: Option<usize>,
    /// (G: roughness, B: metallic)
    pub metal_tex: Option<usize>,
    pub glow: V3,
    pub glow_tex: Option<usize>,
    pub shade_tex: Option<usize>,
    pub metallic: f32,
    pub roughness: f32,
    pub alpha: Alpha,
    pub both_sides: bool,
    /// The colour it had before it was taken out as a picture (`four`).
    pub was: Option<[f32; 4]>,
}

impl Default for Material {
    fn default() -> Self {
        Material { name: String::new(), base: [1.0; 4], base_tex: None, normal_tex: None, metal_tex: None, glow: [0.0; 3], glow_tex: None, shade_tex: None, metallic: 0.0, roughness: 0.8, alpha: Alpha::Solid, both_sides: true, was: None }
    }
}

impl Material {
    pub fn texs(&self) -> [Option<usize>; 5] {
        [self.base_tex, self.normal_tex, self.metal_tex, self.glow_tex, self.shade_tex]
    }
    fn texs_mut(&mut self) -> [&mut Option<usize>; 5] {
        [&mut self.base_tex, &mut self.normal_tex, &mut self.metal_tex, &mut self.glow_tex, &mut self.shade_tex]
    }
}

/// Triangles of one material. `normals`, `uv` and `colors` have an entry a vertex, or none at all.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Part {
    pub name: String,
    pub material: Option<usize>,
    pub pos: Vec<V3>,
    pub normals: Vec<V3>,
    pub uv: Vec<[f32; 2]>,
    /// (linear)
    pub colors: Vec<[f32; 4]>,
    pub tris: Vec<[u32; 3]>,
}

#[derive(Clone, Default)]
pub struct Scene {
    pub parts: Vec<Part>,
    pub materials: Vec<Material>,
    pub images: Vec<Arc<Tex>>,
    /// What its file has that is not kept here: bones, animations.
    pub bones: usize,
    pub moves: usize,
}

impl Scene {
    pub fn of(part: Part) -> Scene {
        Scene { parts: vec![part], ..Scene::default() }
    }
    pub fn faces(&self) -> usize {
        self.parts.iter().map(|p| p.tris.len()).sum()
    }
    pub fn vertices(&self) -> usize {
        self.parts.iter().map(|p| p.pos.len()).sum()
    }
    pub fn bounds(&self) -> Bounds {
        // (of what is drawn: a vertex no face uses does not count)
        Bounds::of(self.parts.iter().flat_map(|p| p.tris.iter().flatten().map(|i| &p.pos[*i as usize])))
    }
    /// What a camera is set for to see all of it.
    pub fn ball(&self) -> raster::Ball {
        raster::Ball::of(&self.bounds(), self.parts.iter().flat_map(|p| p.tris.iter().flatten().map(|i| &p.pos[*i as usize])))
    }
    /// A picture of the scene's, put with the others.
    pub fn put(&mut self, t: Tex) -> usize {
        self.images.push(Arc::new(t));
        self.images.len() - 1
    }
    /// Indices past the vertices and lists of another length than the vertices': an error or nothing, so that the rest
    /// need not ask.
    pub fn checked(mut self) -> Result<Scene, String> {
        for p in &mut self.parts {
            let n = p.pos.len();
            if p.tris.iter().flatten().any(|i| *i as usize >= n) {
                return Err("面指到了不存在的顶点：文件坏了".into());
            }
            if p.normals.len() != n {
                p.normals.clear();
            }
            if p.uv.len() != n {
                p.uv.clear();
            }
            if p.colors.len() != n {
                p.colors.clear();
            }
            if p.pos.iter().flatten().any(|v| !v.is_finite()) {
                return Err("有顶点的坐标不是数：文件坏了".into());
            }
            p.material = p.material.filter(|m| *m < self.materials.len());
        }
        self.parts.retain(|p| !p.tris.is_empty());
        let count = self.images.len();
        for m in &mut self.materials {
            m.texs_mut().into_iter().for_each(|t| *t = t.filter(|i| *i < count));
        }
        if self.parts.is_empty() {
            return Err("里面没有面".into());
        }
        Ok(self)
    }
}

/// What a file is, by its first bytes where they say it, else by its name.
fn format(path: &Path, b: &[u8]) -> String {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or_default().to_ascii_lowercase();
    match b {
        _ if b.starts_with(b"glTF") => "glb".into(),
        _ if b.starts_with(b"Kaydara FBX") => "fbx".into(),
        _ if b.starts_with(b"ply\n") || b.starts_with(b"ply\r") => "ply".into(),
        _ if b.starts_with(b"PXR-USDC") || b.starts_with(b"#usda") => "usdz".into(),
        _ if b.starts_with(b"MM") && ext != "stl" => "3ds".into(),
        _ => ext,
    }
}

pub fn load(path: &Path) -> Result<Scene, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("读不了 {}：{e}", path.display()))?;
    let name = || path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    with(path, &bytes, &|b, format, beside| from_bytes(b, format, beside)).map_err(|e| format!("{}：{e}", name()))
}

/// The same with its bones and what they do, of the kinds that have any (None: another kind).
pub fn moving(path: &Path) -> Option<rig::Rig> {
    let bytes = std::fs::read(path).ok()?;
    with(path, &bytes, &|b, format, beside| match format {
        "glb" | "gltf" | "vrm" | "vrma" => gltf::rig(b, beside, true),
        "fbx" => fbx::rig(b, beside, true),
        _ => Err(String::new()),
    })
    .ok()
    .filter(|r| r.len() > 1)
}

/// The same taken apart: the mesh with its materials, as it was bound, and what moves it, with every movement the file has. (USD's and COLLADA's
/// bones are not read.)
pub fn apart(path: &Path) -> Result<(Scene, Option<bones::Bones>), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("读不了 {}：{e}", path.display()))?;
    let name = || path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let read = |b: &[u8], format: &str, beside: Beside| -> Result<(Scene, Option<bones::Bones>), String> {
        let (scene, bones) = match format {
            "glb" | "gltf" | "vrm" => gltf::apart(b, beside)?,
            "fbx" => {
                let r = fbx::rig(b, beside, true)?;
                bones::of(&r, &r.nodes.iter().map(|n| bones::stand(&n.rest)).collect::<Vec<_>>(), None)
            }
            _ => return from_bytes(b, format, beside).map(|s| (s, None)),
        };
        // (a part with no faces is none: `checked` leaves it out)
        let there: Vec<bool> = scene.parts.iter().map(|p| !p.tris.is_empty()).collect();
        let scene = scene.checked()?;
        let bones = bones.map(|mut b| {
            let mut k = there.iter();
            b.hangs.retain(|_| *k.next().unwrap_or(&false));
            b.checked(&scene.parts)
        });
        Ok((scene, bones.transpose()?))
    };
    with(path, &bytes, &read).map_err(|e| format!("{}：{e}", name()))
}

type Beside<'a> = &'a dyn Fn(&str) -> Option<Vec<u8>>;

/// Does something with a 3D file's bytes, its kind and what lies beside it: its folder, or, of one packed with its pictures
/// in a ZIP, that.
fn with<T>(path: &Path, bytes: &[u8], f: &dyn Fn(&[u8], &str, Beside) -> Result<T, String>) -> Result<T, String> {
    let kind = format(path, bytes);
    if kind != "zip" {
        return f(bytes, &kind, &|name| near(path, name));
    }
    let files = zip::read(bytes)?;
    let (name, b) = main_of(&files).ok_or("ZIP 里没有 3D 文件")?;
    let dir = name.rsplit_once('/').map_or("", |(d, _)| d);
    let beside = |n: &str| {
        let n = n.trim().replace('\\', "/");
        let full = if dir.is_empty() { n.clone() } else { format!("{dir}/{n}") };
        let last = n.rsplit('/').next()?;
        files.iter().find(|(f, _)| *f == full).or_else(|| files.iter().find(|(f, _)| f.rsplit('/').next().is_some_and(|f| f.eq_ignore_ascii_case(last)))).map(|(_, b)| b.clone())
    };
    f(b, &format(Path::new(name), b), &beside)
}

/// The 3D file among others: the kind that holds the most first, the one nearest the top of them.
fn main_of<T>(files: &[(String, T)]) -> Option<(&str, &T)> {
    let place = |n: &str| ["glb", "gltf", "vrm", "fbx", "usdz", "usdc", "usda", "usd", "dae", "obj", "3ds", "3mf", "ply", "stl", "off"].iter().position(|e| n.rsplit('.').next().is_some_and(|x| x.eq_ignore_ascii_case(e)));
    let (n, b) = files.iter().filter(|(n, _)| !n.starts_with("__MACOSX")).filter_map(|f| Some((place(&f.0)?, f))).min_by_key(|(k, f)| (*k, f.0.matches('/').count(), f.0.len()))?.1;
    Some((n, b))
}

/// A file a 3D file names, in its own folder (or under it): its name there, or only its last part.
fn near(path: &Path, name: &str) -> Option<Vec<u8>> {
    let dir = path.parent()?;
    let name = name.trim().replace('\\', "/");
    let inside = !name.starts_with('/') && name.split('/').all(|p| p != "..") && !name.contains(':');
    inside.then(|| std::fs::read(dir.join(&name)).ok()).flatten().or_else(|| std::fs::read(dir.join(name.rsplit('/').next()?)).ok())
}

/// `beside`: reads another file it names.
pub fn from_bytes(b: &[u8], format: &str, beside: Beside) -> Result<Scene, String> {
    match format {
        "glb" | "gltf" | "vrm" => gltf::read(b, beside),
        "fbx" => fbx::rig(b, beside, false).map(|r| r.scene(None)),
        "usdz" | "usd" | "usdc" | "usda" => usd::read(b, beside),
        "dae" => dae::read(b, beside),
        "3ds" => max3::read(b, beside),
        "obj" => obj::read(b, beside),
        "off" => obj::read_off(b),
        "stl" => stl::read(b),
        "ply" => ply::read(b),
        "3mf" => mf3::read(b),
        "blend" | "step" | "stp" | "iges" | "igs" | "max" | "ma" | "mb" | "c4d" | "x3d" | "abc" => Err(format!("{} 在这里读不了：先转成 GLB（用转格式的 API 节点，或从做它的软件导出）", format.to_uppercase())),
        _ => Err("不认识这种 3D 文件：要 GLB、FBX、USDZ、OBJ、STL、PLY、3MF、DAE、3DS 或 OFF".into()),
    }?
    .checked()
}

/// The formats [`save`] writes.
pub const FORMATS: [&str; 5] = ["glb", "obj", "stl", "ply", "3mf"];

/// Writes a scene, in the format its name ends in (an OBJ's material and pictures go beside it).
pub fn save(s: &Scene, path: &Path) -> Result<(), String> {
    let stem = path.file_stem().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or_default().to_ascii_lowercase();
    let put = |p: &Path, b: &[u8]| std::fs::write(p, b).map_err(|e| format!("写不了 {}：{e}", p.display()));
    match ext.as_str() {
        "glb" => put(path, &gltf::write(s)),
        "stl" => put(path, &stl::write(s)),
        "ply" => put(path, &ply::write(s)),
        "3mf" => put(path, &mf3::write(s)),
        "obj" => {
            for (name, b) in obj::write(s, &stem) {
                put(&path.with_file_name(name), &b)?;
            }
            Ok(())
        }
        _ => Err(format!("写不了 {ext}：要 {}", FORMATS.join("、"))),
    }
}
