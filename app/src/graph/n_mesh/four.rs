//! A 3D model on the wires: a mesh, its textures, its normal maps and what moves it, each with a wire of its own (`mesh::four`). A mesh that comes whole
//! (from a program, a tool, a request somebody wrote) has all of it still; a wire for one of the others takes the place of what it has.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::{Value, json};

use super::super::local::{Dirs, cyc};
use super::super::{Data, Px, Ty};
use super::put;
use crate::imgops::hash64;
use crate::mesh::gltf::{self, Paint};
use crate::mesh::{Part, Scene, Tex, bones, four};

/// How many slots a model has: the mesh's, then those of the others.
pub const SLOTS: usize = 4;

type File = (PathBuf, u64);

fn hex(h: u64) -> Value {
    json!(format!("{h:016x}"))
}
fn of_hex(v: &Value) -> Option<u64> {
    u64::from_str_radix(v.as_str()?, 16).ok()
}

/// How a file is known again: its size and when it was written.
fn stamp(path: &Path) -> Option<Value> {
    let m = std::fs::metadata(path).ok()?;
    let at = m.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?.as_nanos() as u64;
    Some(json!([m.len(), at]))
}

/// A picture's own file, as a model had it: what is put together again has it as it came.
fn came(px: u64, dirs: &Dirs) -> impl Iterator<Item = PathBuf> {
    let at = dirs.temp.join(format!("korat_texture_{px:016x}"));
    ["jpg", "png", "webp"].into_iter().map(move |e| at.with_extension(e))
}

/// A normal map that says nothing.
fn flat() -> Px {
    static FLAT: std::sync::OnceLock<Px> = std::sync::OnceLock::new();
    FLAT.get_or_init(|| Px::rgba(image::RgbaImage::from_pixel(four::PLAIN, four::PLAIN, image::Rgba(four::FLAT)))).clone()
}

/// Models taken apart: the meshes, a texture a material of each, their normal maps, what moves them. One that cannot be read here goes on as it is.
pub fn apart(files: &[File], dirs: &Dirs) -> Result<Vec<Option<Data>>, String> {
    let (mut meshes, mut textures, mut normals, mut rigs, mut bumpy) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), false);
    for (path, hash) in files {
        let Ok(f) = four::apart(path) else {
            meshes.push((path.clone(), *hash));
            continue;
        };
        let keep = |p: four::Picture| -> Result<Px, String> {
            let px = Px::rgba(p.img);
            if let Some(t) = &p.came
                && let Some(to) = came(px.hash, dirs).find(|to| to.extension().is_some_and(|e| e == t.kind().1))
                && !to.exists()
            {
                let _ = std::fs::create_dir_all(&dirs.temp);
                std::fs::write(&to, &t.bytes).map_err(|e| format!("写不了 {}：{e}", to.display()))?;
            }
            Ok(px)
        };
        let own: Vec<Px> = f.textures.into_iter().map(keep).collect::<Result<_, _>>()?;
        let bumps: Vec<Px> = f.normals.into_iter().map(keep).collect::<Result<_, _>>()?;
        let of = |v: &[Px]| Value::Array(v.iter().map(|p| hex(p.hash)).collect());
        let from = json!({"from": path.to_string_lossy(), "stamp": stamp(path), "hash": hex(*hash)});
        let rig = f
            .bones
            .map(|b| put(&rig_file(&f.mesh, &b, &from), "glb", dirs))
            .transpose()?;
        let mut note = from;
        (note["textures"], note["normals"], note["rig"], note["materials"]) = (of(&own), of(&bumps), rig.as_ref().map_or(Value::Null, |r| hex(r.1)), json!(f.materials));
        meshes.push(put(&gltf::write_noted(&f.mesh, None, &note), "glb", dirs)?);
        // (one has normal maps: so that each material of all has one, those of another say nothing)
        bumpy |= !bumps.is_empty();
        normals.push(if bumps.is_empty() { vec![flat(); own.len()] } else { bumps });
        textures.extend(own);
        rigs.extend(rig);
    }
    let normals = if bumpy { normals.concat() } else { Vec::new() };
    Ok(vec![Some(Data::Files(Ty::Mesh, meshes)), Some(Data::Image(textures)), Some(Data::Image(normals)), Some(Data::Files(Ty::Rig, rigs))])
}

/// What moves a mesh, as a file: that mesh with it, bare, so that it is known which it is of, and seen by itself.
pub fn rig_file(mesh: &Scene, b: &bones::Bones, note: &Value) -> Vec<u8> {
    let bare = |p: &Part| Part { name: p.name.clone(), pos: p.pos.clone(), normals: p.normals.clone(), tris: p.tris.clone(), ..Part::default() };
    gltf::write_noted(&Scene { parts: mesh.parts.iter().map(bare).collect(), ..Scene::default() }, Some(b), note)
}

/// What a mesh was taken from, and what came of that.
#[derive(Default)]
struct Note {
    from: Option<File>,
    textures: Vec<u64>,
    normals: Vec<u64>,
    rig: Option<u64>,
    materials: Vec<Option<usize>>,
}

impl Note {
    fn of(path: &Path) -> Option<Note> {
        let v = gltf::note(path)?;
        let list = |k: &str| v[k].as_array().into_iter().flatten().filter_map(of_hex).collect();
        // (another file by now, under its name: the mesh and the others are all there is of the one it was)
        let from = v["from"].as_str().map(PathBuf::from).filter(|p| stamp(p).is_some_and(|s| s == v["stamp"])).zip(of_hex(&v["hash"]));
        Some(Note { from, textures: list("textures"), normals: list("normals"), rig: of_hex(&v["rig"]), materials: serde_json::from_value(v["materials"].clone()).unwrap_or_default() })
    }
}

/// The file a movement came in, as it is, where it is still there.
pub fn moves_file(f: &File) -> File {
    Note::of(&f.0).and_then(|n| n.from).unwrap_or_else(|| f.clone())
}

fn pictures(d: Option<&Data>) -> &[Px] {
    if let Some(Data::Image(v)) = d { v } else { &[] }
}
fn files(d: Option<&Data>) -> &[File] {
    if let Some(Data::Files(_, v)) = d { v } else { &[] }
}

/// Models put together of what came into a model's slots. The textures are one a material, of all the models one after the other; one alone is every
/// material's, and as many sets as there are make as many models. One of which nothing is another than it was is the file it was.
pub fn whole(ins: &[Option<Data>], dirs: &Dirs) -> Result<Vec<File>, String> {
    let at = |i: usize| ins.get(i).and_then(Option::as_ref);
    let (meshes, textures, normals, rigs) = (files(at(0)), pictures(at(1)), pictures(at(2)), files(at(3)));
    if meshes.is_empty() {
        return Err("少 3D 网格".into());
    }
    if textures.is_empty() && normals.is_empty() && rigs.is_empty() {
        return Ok(meshes.to_vec());
    }
    let notes: Vec<Option<Note>> = meshes.iter().map(|m| Note::of(&m.0)).collect();
    let mut starts = vec![0usize];
    for (m, n) in meshes.iter().zip(&notes) {
        let has = match n {
            Some(n) => n.materials.len(),
            None if textures.is_empty() && normals.is_empty() => 1,
            None => four::materials(&m.0)?,
        };
        starts.push(starts.last().unwrap() + has);
    }
    let all = starts[meshes.len()].max(1);
    let sets = |v: &[Px], what: &str| -> Result<usize, String> {
        match v.len() {
            0 | 1 => Ok(1),
            n if n % all == 0 => Ok(n / all),
            n => Err(format!("{n} 张{what}对不上 {all} 种材质：一种材质一张，或者只给一张")),
        }
    };
    // (one that came with a mesh goes with it, wherever it is in the list)
    let of_theirs = rigs.iter().all(|r| notes.iter().flatten().any(|n| n.rig == Some(r.1)));
    let moves = match rigs.len() {
        0 | 1 => 1,
        _ if of_theirs => 1,
        n if n % meshes.len() == 0 => n / meshes.len(),
        n => return Err(format!("{n} 个骨骼动画对不上 {} 个网格", meshes.len())),
    };
    let rounds = sets(textures, "贴图")?.max(sets(normals, "法线贴图")?).max(moves);
    let mut kept: std::collections::HashMap<u64, Arc<Tex>> = std::collections::HashMap::new();
    let mut tex = |p: &Px, name: &str| -> Arc<Tex> {
        kept.entry(p.hash).or_insert_with(|| {
            let own = came(p.hash, dirs).find_map(|f| std::fs::read(f).ok());
            Arc::new(own.map_or_else(|| Tex::png(name, &p.to_rgba()), |b| Tex::of(name, b)))
        })
        .clone()
    };
    let mut out = Vec::new();
    for j in 0..rounds * meshes.len() {
        let k = j % meshes.len();
        let (mesh, note) = (&meshes[k], notes[k].as_ref());
        let mine = |v: &[Px]| -> Vec<Px> { if v.is_empty() { Vec::new() } else { (starts[k]..starts[k + 1]).map(|m| cyc(v, j / meshes.len() * all + m).clone()).collect() } };
        let (t, mut n) = (mine(textures), mine(normals));
        if n.iter().all(|p| p.hash == flat().hash) {
            n.clear();
        }
        let rig = match rigs.len() {
            0 => None,
            1 if !of_theirs => Some(&rigs[0]),
            _ if of_theirs => rigs.iter().find(|r| note.is_some_and(|n| n.rig == Some(r.1))),
            _ => Some(cyc(rigs, j)),
        };
        let hashes = |v: &[Px]| v.iter().map(|p| p.hash).collect::<Vec<u64>>();
        let same_rig = note.is_some_and(|n| n.rig == rig.map(|r| r.1));
        if let Some(note) = note.filter(|_| same_rig)
            && let Some(from) = &note.from
        {
            if hashes(&t) == note.textures && hashes(&n) == note.normals {
                out.push(from.clone());
                continue;
            }
            // (other pictures on it, and all the rest of its file as it is)
            if t.len() == note.textures.len()
                && let Some(made) = repainted(from, mesh, note, (&t, &n), &mut tex, dirs)?
            {
                out.push(made);
                continue;
            }
        }
        let what = (mesh.1, hashes(&t), hashes(&n), rig.map(|r| r.1));
        out.push(made(hash64(format!("{what:?}").as_bytes()), dirs, || {
            let (t, n): (Vec<_>, Vec<_>) = (t.iter().map(|p| tex(p, "color")).collect(), n.iter().map(|p| tex(p, "normal")).collect());
            let (s, b) = four::whole(&mesh.0, &t, &n, rig.map(|r| r.0.as_path()))?;
            Ok(Some(gltf::write_with(&s, b.as_ref())))
        })?
        .ok_or("网格是空的")?);
    }
    Ok(out)
}

/// A file made of what has this hash: once.
fn made(hash: u64, dirs: &Dirs, make: impl FnOnce() -> Result<Option<Vec<u8>>, String>) -> Result<Option<File>, String> {
    let to = dirs.temp.join(format!("korat_model_{hash:016x}.glb"));
    if !to.is_file() {
        let Some(bytes) = make()? else { return Ok(None) };
        let part = crate::outputs::next_temp(&dirs.temp, "part");
        std::fs::write(&part, bytes).and_then(|()| std::fs::rename(&part, &to)).map_err(|e| format!("写不了 {}：{e}", to.display()))?;
    }
    Ok(Some((to, hash)))
}

fn repainted(from: &File, mesh: &File, note: &Note, (t, n): (&[Px], &[Px]), tex: &mut dyn FnMut(&Px, &str) -> Arc<Tex>, dirs: &Dirs) -> Result<Option<File>, String> {
    let hashes = |v: &[Px]| v.iter().map(|p| p.hash).collect::<Vec<u64>>();
    let what = ("repainted", from.1, hashes(t), hashes(n));
    made(hash64(format!("{what:?}").as_bytes()), dirs, || {
        let (Some(own), Ok(bytes), Ok(s)) = (note.materials.iter().copied().collect::<Option<Vec<usize>>>(), std::fs::read(&from.0), crate::mesh::load(&mesh.0)) else { return Ok(None) };
        let mut all: Vec<(usize, bool, Option<Arc<Tex>>, [f32; 4])> = Vec::new();
        for (k, m) in own.iter().enumerate() {
            if t[k].hash != note.textures[k] {
                match four::is(&s.materials[k], &t[k].to_rgba()) {
                    four::Is::Colour(c) => all.push((*m, false, None, c)),
                    four::Is::Picture => {
                        four::lies(&s, k)?;
                        all.push((*m, false, Some(tex(&t[k], "color")), [1.0; 4]));
                    }
                }
            }
            // (no wire: none)
            let had = note.normals.get(k);
            match n.get(k) {
                Some(p) if had == Some(&p.hash) => {}
                Some(p) if four::one_colour(&p.to_rgba()).is_none() => {
                    four::lies(&s, k)?;
                    all.push((*m, true, Some(tex(p, "normal")), [1.0; 4]));
                }
                _ if had.is_some() => all.push((*m, true, None, [1.0; 4])),
                _ => {}
            }
        }
        let what: Vec<(usize, bool, Paint)> = all.iter().map(|(m, normal, t, c)| (*m, *normal, t.as_ref().map_or(Paint::Colour(*c), |t| Paint::With(t)))).collect();
        Ok(gltf::repainted(&bytes, &what))
    })
}

/// A model and what moves it, at a movement (from 1; 0 or none there is: as it stands).
pub fn moving(path: &Path, clip: usize) -> Option<(crate::mesh::Scene, bones::Bones, usize)> {
    let (s, b) = crate::mesh::apart(path).ok()?;
    let b = b?;
    let clip = clip.checked_sub(1).filter(|c| *c < b.clips.len())?;
    Some((s, b, clip))
}
