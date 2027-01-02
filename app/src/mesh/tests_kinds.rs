//! The kinds of 3D files, splats and movements others make: a small one of each written here and read back, and what
//! becomes of all of them when they are broken.

use super::math::*;
use super::tests::cloud;
use super::*;
use serde_json::json;

fn none(_: &str) -> Option<Vec<u8>> {
    None
}
fn is(a: V3, b: V3) -> bool {
    len(sub(a, b)) < 1e-3
}

/// A square of two materials' halves on a node that moves up and turns, a bone that pulls at its upper edge.
const FBX: &str = r#"; FBX 7.4.0 project file
GlobalSettings: { Properties70: { P: "UpAxis", "int", "Integer", "",1
 P: "UpAxisSign", "int", "Integer", "",1
 P: "FrontAxis", "int", "Integer", "",2
 P: "FrontAxisSign", "int", "Integer", "",1
 P: "CoordAxis", "int", "Integer", "",0
 P: "CoordAxisSign", "int", "Integer", "",1
 P: "UnitScaleFactor", "double", "Number", "",100
} }
Objects: {
 Geometry: 10, "Geometry::sheet", "Mesh" {
  Vertices: *12 { a: 0,0,0,1,0,0,1,1.5,0,0,1.5,0 }
  PolygonVertexIndex: *4 { a: 0,1,2,-4 }
  LayerElementNormal: 0 { MappingInformationType: "AllSame"
   ReferenceInformationType: "Direct"
   Normals: *3 { a: 0,0,1 }
  }
  LayerElementUV: 0 { MappingInformationType: "ByPolygonVertex"
   ReferenceInformationType: "IndexToDirect"
   UV: *8 { a: 0,0,1,0,1,1,0,1 }
   UVIndex: *4 { a: 0,1,2,3 }
  }
 }
 Model: 20, "Model::Sheet", "Mesh" { Properties70: { P: "Lcl Translation", "Lcl Translation", "", "A",2,0,0
 } }
 Model: 21, "Model::Bone", "LimbNode" { Properties70: { P: "Lcl Translation", "Lcl Translation", "", "A",2,0,0
 } }
 Model: 22, "Model::Tip", "LimbNode" { Properties70: { P: "Lcl Translation", "Lcl Translation", "", "A",0,1,0
 } }
 Material: 30, "Material::Red", "" { Properties70: { P: "DiffuseColor", "Color", "", "A",1,0,0
 } }
 Deformer: 40, "Deformer::Skin", "Skin" { Version: 101 }
 Deformer: 41, "SubDeformer::Bone", "Cluster" { Indexes: *2 { a: 2,3 }
  Weights: *2 { a: 1.5,1.5 }
  Transform: *16 { a: 1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1 }
 }
 Deformer: 42, "SubDeformer::Tip", "Cluster" { Indexes: *1 { a: 2 }
  Weights: *1 { a: 0.0 }
  Transform: *16 { a: 1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1 }
 }
 AnimationStack: 50, "AnimStack::Take", "" { }
 AnimationLayer: 51, "AnimLayer::Base", "" { }
 AnimationCurveNode: 52, "AnimCurveNode::T", "" { Properties70: { P: "d|X", "Number", "", "A",2
 P: "d|Y", "Number", "", "A",0
 } }
 AnimationCurve: 53, "AnimCurve::", "" { KeyTime: *2 { a: 0,46186158000 }
  KeyValueFloat: *2 { a: 0.5,1.5 }
 }
}
Connections: {
 C: "OO",20,0
 C: "OO",10,20
 C: "OO",30,20
 C: "OO",21,0
 C: "OO",22,21
 C: "OO",40,10
 C: "OO",41,40
 C: "OO",21,41
 C: "OO",42,40
 C: "OO",22,42
 C: "OO",51,50
 C: "OO",52,51
 C: "OP",52,21, "Lcl Translation"
 C: "OP",53,52, "d|Y"
}
"#;

#[test]
fn an_fbx_as_text_and_packed() {
    for (b, what) in [(FBX.as_bytes().to_vec(), "text"), (fbx::tests::packed(FBX.as_bytes()), "packed")] {
        let r = fbx::rig(&b, &none, true).unwrap();
        assert_eq!((r.moves, r.skins.len(), r.len()), (1, 1, 31), "{what}");
        // (what no bone pulls at stays with its node; the upper edge goes with the bone, which half way is at 1)
        let s = r.scene(Some(15));
        let p = &s.parts[0];
        assert_eq!((s.materials[0].base, p.material, p.tris.len()), ([1.0, 0.0, 0.0, 1.0], Some(0), 2));
        assert!(p.pos.iter().any(|p| is(*p, [2.0, 0.0, 0.0])) && p.pos.iter().any(|p| is(*p, [3.0, 2.5, 0.0])), "{what} {:?}", p.pos);
        assert!(p.normals.iter().all(|n| is(*n, [0.0, 0.0, 1.0])) && p.uv.contains(&[1.0, 0.0]));
        let m = r.motion().unwrap();
        assert_eq!((m.joints.len(), m.frames.len()), (2, 31));
        assert!(is(m.pose(0)[1], [2.0, 1.5, 0.0]) && is(m.pose(30)[1], [2.0, 2.5, 0.0]), "{:?}", m.pose(30));
        assert_eq!(from_bytes(&b, "fbx", &none).unwrap().vertices(), 4);
    }
    assert!(fbx::rig(b"Kaydara FBX Binary  \0\x1a\0\xb0\x17\0\0", &none, false).is_err_and(|e| e.contains("6.0")));
}

/// Items of `stride` bytes, as meshoptimizer packs vertices (its plainest way: every byte's change as it is).
fn pack_items(items: &[u8], stride: usize) -> Vec<u8> {
    let count = items.len() / stride;
    let zig = |v: u8| (v << 1) ^ if v & 128 != 0 { 255 } else { 0 };
    let most = (8192 / stride).min(256) & !15;
    let mut last = items[..stride].to_vec();
    let mut out = vec![0xA0];
    for block in items.chunks(most * stride) {
        let n = block.len() / stride;
        let groups = n.div_ceil(16);
        for k in 0..stride {
            let mut head = vec![0u8; groups.div_ceil(4)];
            (0..groups).for_each(|g| head[g / 4] |= 3 << (g % 4 * 2));
            out.extend(head);
            let mut before = last[k];
            let mut data: Vec<u8> = (0..n)
                .map(|i| {
                    let v = block[i * stride + k];
                    let d = zig(v.wrapping_sub(before));
                    before = v;
                    d
                })
                .collect();
            data.resize(groups * 16, 0);
            out.extend(data);
        }
        last = block[(n - 1) * stride..].to_vec();
    }
    assert!(count > 0);
    let tail = stride.max(32);
    out.extend(vec![0; tail - stride]);
    out.extend(&items[..stride]);
    out
}

/// Triangles packed, each written out whole.
fn pack_triangles(ids: &[u32]) -> Vec<u8> {
    let mut out = vec![0xE1];
    out.extend(vec![0xFF; ids.len() / 3]);
    let mut last = 0u32;
    for t in ids.chunks_exact(3) {
        out.push(0xFF);
        for i in t {
            let d = i.wrapping_sub(last) as i32;
            let mut v = ((d << 1) ^ (d >> 31)) as u32;
            last = *i;
            while v > 127 {
                out.push(v as u8 | 128);
                v >>= 7;
            }
            out.push(v as u8);
        }
    }
    out.extend([0; 16]);
    out
}

/// A GLB whose places and triangles are packed, and whose node moves.
fn small_glb() -> Vec<u8> {
    let ball = shapes::shape(1, [1.0, 1.0, 1.0], 24).parts.remove(0);
    let places: Vec<u8> = ball.pos.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
    let ids: Vec<u32> = ball.tris.iter().flatten().copied().collect();
    let (a, b) = (pack_items(&places, 12), pack_triangles(&ids));
    let mut bin = a.clone();
    bin.resize(bin.len().next_multiple_of(4), 0);
    let second = bin.len();
    bin.extend(&b);
    bin.resize(bin.len().next_multiple_of(4), 0);
    let third = bin.len();
    [0.0f32, 1.0].iter().chain(&[0.0, 0.0, 0.0, 0.0, 2.0, 0.0]).for_each(|v| bin.extend(v.to_le_bytes()));
    let packed = |from: usize, size: usize, stride: usize, count: usize, mode: &str| json!({"buffer": 0, "byteOffset": from, "byteLength": size, "byteStride": stride, "count": count, "mode": mode});
    let v = json!({
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": "ball", "children": [1]}, {"name": "tip", "translation": [0, 1, 0]}],
        "extensionsUsed": ["EXT_meshopt_compression"], "extensionsRequired": ["EXT_meshopt_compression"],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": ball.pos.len(), "type": "VEC3"}, {"bufferView": 1, "componentType": 5125, "count": ids.len(), "type": "SCALAR"},
            {"bufferView": 2, "componentType": 5126, "count": 2, "type": "SCALAR"}, {"bufferView": 2, "byteOffset": 8, "componentType": 5126, "count": 2, "type": "VEC3"},
        ],
        "bufferViews": [
            {"buffer": 1, "byteLength": places.len(), "byteStride": 12, "extensions": {"EXT_meshopt_compression": packed(0, a.len(), 12, ball.pos.len(), "ATTRIBUTES")}},
            {"buffer": 1, "byteOffset": places.len().next_multiple_of(4), "byteLength": ids.len() * 4, "extensions": {"EXT_meshopt_compression": packed(second, b.len(), 4, ids.len(), "TRIANGLES")}},
            {"buffer": 0, "byteOffset": third, "byteLength": 32},
        ],
        "buffers": [{"byteLength": bin.len()}, {"byteLength": places.len() + ids.len() * 4 + 4, "extensions": {"EXT_meshopt_compression": {"fallback": true}}}],
        "animations": [{"channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}}], "samplers": [{"input": 2, "output": 3}]}],
    });
    let mut text = v.to_string().into_bytes();
    text.resize(text.len().next_multiple_of(4), b' ');
    let mut out = b"glTF".to_vec();
    [2, (28 + text.len() + bin.len()) as u32, text.len() as u32].iter().for_each(|v| out.extend(v.to_le_bytes()));
    out.extend(b"JSON");
    out.extend(text);
    out.extend((bin.len() as u32).to_le_bytes());
    out.extend(b"BIN\0");
    out.extend(bin);
    out
}

#[test]
fn a_packed_glb_that_moves() {
    let ball = shapes::shape(1, [1.0, 1.0, 1.0], 24).parts.remove(0);
    let r = gltf::rig(&small_glb(), &none, true).unwrap();
    let s = r.scene(Some(0));
    assert_eq!((&s.parts[0].pos, &s.parts[0].tris), (&ball.pos, &ball.tris));
    assert_eq!(r.len(), 31);
    assert!(is(r.scene(Some(15)).parts[0].pos[0], add(ball.pos[0], [0.0, 1.0, 0.0])));
}

const USDA: &str = r#"#usda 1.0
(
    defaultPrim = "top"
    metersPerUnit = 0.01
    upAxis = "Z"
    customLayerData = { int[] version = [1, 2] }
)
def Xform "top"
{
    double3 xformOp:translate = (0, 0, 100)
    uniform token[] xformOpOrder = ["xformOp:translate"]
    def Mesh "sheet" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [(0, 0, 0), (100, 0, 0), (100, 0, 100), (0, 0, 100)]
        texCoord2f[] primvars:st = [(0, 0), (1, 0), (1, 1), (0, 1)] (
            interpolation = "faceVarying"
        )
        rel material:binding = </top/look>
    }
    def Sphere "ball" { double radius = 10 }
    def Material "look"
    {
        token outputs:surface.connect = </top/look/s.outputs:surface>
        def Shader "s"
        {
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor = (0.2, 0.4, 0.6)
            float inputs:roughness = 0.3
            token outputs:surface
        }
    }
}
"#;

#[test]
fn a_usd_scene() {
    for b in [USDA.as_bytes().to_vec(), zip::write(&[("a.usda", USDA.as_bytes())])] {
        let s = from_bytes(&b, if b[0] == b'P' { "usdz" } else { "usda" }, &none).unwrap();
        let p = s.parts.iter().find(|p| p.name == "sheet").unwrap();
        assert!(is(p.pos[0], [0.0, 1.0, 0.0]) && is(p.pos[2], [1.0, 2.0, 0.0]), "{:?}", p.pos);
        let m = &s.materials[p.material.unwrap()];
        assert!((m.base[1] - 0.4).abs() < 1e-6 && (m.roughness - 0.3).abs() < 1e-6 && p.uv.len() == 4);
        assert_eq!((s.parts.len(), p.tris.len()), (2, 2));
        let ball = Bounds::of(s.parts.iter().find(|p| p.name == "ball").unwrap().pos.iter());
        assert!(is(ball.lo, [-0.1, 0.9, -0.1]) && is(ball.hi, [0.1, 1.1, 0.1]), "{:?} {:?}", ball.lo, ball.hi);
    }
}

const DAE: &str = r##"<?xml version="1.0"?><COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
<asset><unit meter="0.01"/><up_axis>Z_UP</up_axis></asset>
<library_effects><effect id="fx"><profile_COMMON><technique sid="c"><lambert><diffuse><color>0.1 0.5 0.9 1</color></diffuse></lambert></technique></profile_COMMON></effect></library_effects>
<library_materials><material id="m" name="blue"><instance_effect url="#fx"/></material></library_materials>
<library_geometries><geometry id="g"><mesh>
<source id="p"><float_array id="pa" count="12">0 0 0 100 0 0 100 0 100 0 0 100</float_array><technique_common><accessor source="#pa" count="4" stride="3"/></technique_common></source>
<vertices id="v"><input semantic="POSITION" source="#p"/></vertices>
<polylist material="s" count="1"><input semantic="VERTEX" source="#v" offset="0"/><vcount>4</vcount><p>0 1 2 3</p></polylist></mesh></geometry></library_geometries>
<library_visual_scenes><visual_scene id="s"><node name="n"><translate>0 0 100</translate><rotate>0 0 1 90</rotate><instance_geometry url="#g"><bind_material><technique_common><instance_material symbol="s" target="#m"/></technique_common></bind_material></instance_geometry></node></visual_scene></library_visual_scenes>
<scene><instance_visual_scene url="#s"/></scene></COLLADA>"##;

#[test]
fn a_collada_scene() {
    let s = from_bytes(DAE.as_bytes(), "dae", &none).unwrap();
    let p = &s.parts[0];
    // (a quarter turned about what was up, then up by one)
    assert!(p.pos.iter().any(|p| is(*p, [0.0, 1.0, -1.0])) && p.pos.iter().any(|p| is(*p, [0.0, 2.0, 0.0])), "{:?}", p.pos);
    assert_eq!((p.tris.len(), s.materials[0].base, s.materials[0].name.as_str()), (2, [0.1, 0.5, 0.9, 1.0], "blue"));
}

fn chunk(id: u16, body: &[u8]) -> Vec<u8> {
    let mut v = id.to_le_bytes().to_vec();
    v.extend((body.len() as u32 + 6).to_le_bytes());
    v.extend(body);
    v
}

fn small_3ds() -> Vec<u8> {
    let points: Vec<u8> = [4u16.to_le_bytes().to_vec(), [0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0].iter().flat_map(|v| v.to_le_bytes()).collect()].concat();
    let using = chunk(0x4130, &[b"paint\0".to_vec(), [2u16, 0, 1].iter().flat_map(|v| v.to_le_bytes()).collect()].concat());
    let faces: Vec<u8> = [[2u16, 0, 1, 2, 0, 0, 2, 3, 0].iter().flat_map(|v| v.to_le_bytes()).collect(), using].concat();
    let object = [b"thing\0".to_vec(), chunk(0x4100, &[chunk(0x4110, &points), chunk(0x4120, &faces)].concat())].concat();
    let paint = [chunk(0xA000, b"paint\0"), chunk(0xA020, &chunk(0x11, &[255, 0, 0]))].concat();
    chunk(0x4D4D, &chunk(0x3D3D, &[chunk(0xAFFF, &paint), chunk(0x4000, &object)].concat()))
}

#[test]
fn a_3ds() {
    let s = from_bytes(&small_3ds(), "3ds", &none).unwrap();
    let p = &s.parts[0];
    assert_eq!((p.name.as_str(), p.tris.len(), s.materials[p.material.unwrap()].base), ("thing", 2, [1.0, 0.0, 0.0, 1.0]));
    assert!(p.pos.iter().any(|p| is(*p, [1.0, 1.0, 0.0])), "{:?}", p.pos);
}

/// GaussianSplats3D's packed kind (`level` 0: whole numbers of four bytes, 1: of two in buckets).
fn small_ksplat(level: u16, n: usize) -> Vec<u8> {
    let s = cloud(n);
    let half = |v: f32| -> u16 {
        let b = v.to_bits();
        let e = (b >> 23 & 255) as i32 - 112;
        if e <= 0 { 0 } else { (b >> 16 & 0x8000) as u16 | (e as u16) << 10 | (b >> 13 & 1023) as u16 }
    };
    let mut head = vec![0u8; 4096];
    let each = if level == 0 { 44 } else { 24 };
    (head[4..8].copy_from_slice(&1u32.to_le_bytes()), head[20..22].copy_from_slice(&level.to_le_bytes()));
    let mut section = vec![0u8; 1024];
    let mut put = |at: usize, v: u32| section[at..at + 4].copy_from_slice(&v.to_le_bytes());
    // (one bucket, not full, about the middle)
    let buckets = u32::from(level > 0);
    [n as u32, n as u32, 256, buckets, 4f32.to_bits(), 12 * buckets, 32767, 0, 0, buckets].iter().enumerate().for_each(|(i, v)| put(i * 4, *v));
    let mut out = [head, section].concat();
    if level > 0 {
        out.extend((n as u32).to_le_bytes());
        out.extend([0; 12]);
    }
    let before = out.len();
    for i in 0..n {
        // (as they lie in it: Y down)
        let (p, q) = ([s.pos[i][0], -s.pos[i][1], -s.pos[i][2]], s.turn[i]);
        let rest: Vec<f32> = s.size[i].into_iter().chain([q[3], q[0], -q[1], -q[2]]).collect();
        if level == 0 {
            p.iter().chain(&rest).for_each(|v| out.extend(v.to_le_bytes()));
        } else {
            p.iter().for_each(|v| out.extend(((v / 2.0 * 32767.0 + 32767.0).round() as u16).to_le_bytes()));
            rest.iter().for_each(|v| out.extend(half(*v).to_le_bytes()));
        }
        out.extend(s.color[i].map(|v| (v * 255.0).round() as u8));
    }
    assert_eq!(out.len(), before + n * each);
    out
}

/// SPZ's fourth version: every list packed by itself.
fn small_spz4(n: usize) -> Vec<u8> {
    use ruzstd::encoding::{CompressionLevel, compress_to_vec};
    let old = zip::gunzip(&splat_bytes("spz", n)).unwrap();
    let wide = [9usize, 1, 3, 3, 3, 9];
    let mut at = 16;
    let mut runs = Vec::new();
    for (k, w) in wide.into_iter().enumerate() {
        let mut run = old[at..at + n * w].to_vec();
        at += n * w;
        if k == 4 {
            // (no turn: the largest is the last)
            run = (0..n).flat_map(|_| (3u32 << 30).to_le_bytes()).collect();
        }
        runs.push(run);
    }
    let packed: Vec<Vec<u8>> = runs.iter().map(|r| compress_to_vec(r.as_slice(), CompressionLevel::Fastest)).collect();
    let mut out = old[..16].to_vec();
    out[4] = 4;
    out[15] = 6;
    out.extend(32u32.to_le_bytes());
    out.resize(32, 0);
    for (p, r) in packed.iter().zip(&runs) {
        out.extend((p.len() as u64).to_le_bytes());
        out.extend((r.len() as u64).to_le_bytes());
    }
    packed.iter().for_each(|p| out.extend(p));
    out
}

fn splat_bytes(ext: &str, n: usize) -> Vec<u8> {
    let path = std::env::temp_dir().join(format!("korat-kinds-{}-{:x}.{ext}", std::process::id(), fastrand::u64(..)));
    splat::save(&cloud(n), &path).unwrap();
    let b = std::fs::read(&path).unwrap();
    let _ = std::fs::remove_file(path);
    b
}

fn small_sog(version: u64) -> Vec<u8> {
    let s = cloud(256);
    let png = |f: &dyn Fn(usize) -> [u8; 4]| {
        let mut b = Vec::new();
        image::RgbaImage::from_fn(16, 16, |x, y| image::Rgba(f((y * 16 + x) as usize))).write_to(&mut std::io::Cursor::new(&mut b), image::ImageFormat::WebP).unwrap();
        b
    };
    let part = |v: f32, lo: f32, hi: f32, of: f32| ((v - lo) / (hi - lo) * of).round().clamp(0.0, of);
    let far = |i: usize, c: usize| {
        let v = if c == 0 { s.pos[i][c] } else { -s.pos[i][c] };
        part(v.signum() * (v.abs() + 1.0).ln(), -1.0, 1.0, 65535.0) as u16
    };
    let book: Vec<f32> = (0..256).map(|i| -8.0 + i as f32 / 255.0 * 10.0).collect();
    let low = png(&|i| [far(i, 0) as u8, far(i, 1) as u8, far(i, 2) as u8, 255]);
    let high = png(&|i| [(far(i, 0) >> 8) as u8, (far(i, 1) >> 8) as u8, (far(i, 2) >> 8) as u8, 255]);
    let size = png(&|i| [0, 1, 2].map(|c| part(s.size[i][c].ln(), -8.0, 2.0, 255.0) as u8).into_iter().chain([255]).collect::<Vec<_>>().try_into().unwrap());
    let turn = png(&|_| if version == 3 { [128, 128, 128, 255] } else { [128, 128, 128, 252] });
    let solid = |v: f32| if version == 3 { (v.sqrt() * 204.0).round() as u8 } else { (v * 255.0).round() as u8 };
    let color = png(&|i| {
        let c = |k: usize| part((s.color[i][k] - 0.5) / 0.282_094_8, -8.0, 2.0, 255.0) as u8;
        [c(0), c(1), c(2), solid(s.color[i][3])]
    });
    let meta = json!({
        "version": version, "count": 256, "means": {"mins": [-1.0, -1.0, -1.0], "maxs": [1.0, 1.0, 1.0], "files": ["l.webp", "u.webp"]},
        "scales": {"codebook": book, "files": ["s.webp"]}, "quats": {"files": ["q.webp"]}, "sh0": {"codebook": book, "files": ["c.webp"]},
    });
    zip::write(&[("meta.json", meta.to_string().as_bytes()), ("l.webp", &low), ("u.webp", &high), ("s.webp", &size), ("q.webp", &turn), ("c.webp", &color)])
}

#[test]
fn splats_others_pack() {
    for (b, ext, n) in [(small_ksplat(0, 200), "ksplat", 200), (small_ksplat(1, 200), "ksplat", 200), (small_spz4(200), "spz", 200), (small_sog(2), "sog", 256), (small_sog(3), "sog", 256)] {
        let (s, t) = (cloud(n), splat::from_bytes(&b, ext).unwrap());
        assert_eq!(t.len(), n, "{ext}");
        for i in [0, 7, n - 1] {
            assert!(len(sub(s.pos[i], t.pos[i])) < 2e-3 && len(sub(s.size[i], t.size[i])) < 0.02, "{ext} {i}: {:?} {:?}; {:?} {:?}", s.pos[i], t.pos[i], s.size[i], t.size[i]);
            assert!((0..4).all(|c| (s.color[i][c] - t.color[i][c]).abs() < 0.012 && (s.turn[i][c].abs() - t.turn[i][c].abs()).abs() < 0.02), "{ext} {i}: {:?} {:?} {:?}", s.color[i], t.color[i], t.turn[i]);
        }
    }
}

fn numbers(kind: &str, shape: &str, data: Vec<u8>) -> Vec<u8> {
    let head = format!("{{'descr': '{kind}', 'fortran_order': False, 'shape': ({shape}), }}\n");
    [b"\x93NUMPY\x01\0".to_vec(), (head.len() as u16).to_le_bytes().to_vec(), head.into_bytes(), data].concat()
}

fn small_vmd() -> Vec<u8> {
    let mut b = b"Vocaloid Motion Data 0002".to_vec();
    b.resize(50, 0);
    b.extend(2u32.to_le_bytes());
    // (センター, moved up by the second key)
    for (t, y) in [(0u32, 0f32), (30, 5.0)] {
        let mut row = b"\x83\x5A\x83\x93\x83\x5E\x81\x5B".to_vec();
        row.resize(15, 0);
        row.extend(t.to_le_bytes());
        [0.0, y, 0.0, 0.0, 0.0, 0.0, 1.0].iter().for_each(|v: &f32| row.extend(v.to_le_bytes()));
        row.resize(111, 0);
        b.extend(row);
    }
    b
}

fn small_c3d() -> Vec<u8> {
    let mut b = vec![0u8; 1024];
    (b[0], b[1], b[512 + 3]) = (2, 0x50, 84);
    let mut put = |at: usize, v: &[u8]| b[at..at + v.len()].copy_from_slice(v);
    // (two markers, three frames, as floats, from the third block)
    [(2, 2u16), (4, 0), (6, 1), (8, 3), (16, 3)].iter().for_each(|(at, v)| put(*at, &v.to_le_bytes()));
    put(12, &(-1f32).to_le_bytes());
    put(20, &60f32.to_le_bytes());
    for t in 0..3 {
        for m in 0..2 {
            [m as f32, t as f32, 1.0, 0.0].iter().for_each(|v| b.extend(v.to_le_bytes()));
        }
    }
    b
}

const TRC: &str = "PathFileType\t4\t(X/Y/Z)\tm.trc\nDataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\n50\t50\t2\t2\tm\nFrame#\tTime\tA\t\t\tB\t\t\n\t\tX1\tY1\tZ1\tX2\tY2\tZ2\n\n1\t0\t0\t0\t0\t0\t1\t0\n2\t0.02\t0\t0.1\t0\t0\t1.1\t0\n";

/// Eighteen points of somebody standing, in a picture 512 wide.
fn standing(dx: f32) -> Vec<f32> {
    let p = [
        (0.5, 0.12),
        (0.5, 0.25),
        (0.4, 0.26),
        (0.33, 0.4),
        (0.28, 0.52),
        (0.6, 0.26),
        (0.67, 0.4),
        (0.7, 0.52),
        (0.44, 0.52),
        (0.42, 0.72),
        (0.41, 0.92),
        (0.56, 0.52),
        (0.58, 0.72),
        (0.6, 0.92),
        (0.48, 0.1),
        (0.52, 0.1),
        (0.46, 0.11),
        (0.54, 0.11),
    ];
    p.iter().flat_map(|(x, y)| [x * 512.0 + dx, y * 768.0, 0.9]).collect()
}

#[test]
fn poses_as_json() {
    let two = json!({"canvas_width": 512, "canvas_height": 768, "people": [{"pose_keypoints_2d": standing(0.0)}, {"pose_keypoints_2d": standing(200.0)}]});
    let m = pose::json(&two, false).unwrap();
    assert_eq!((m.people, m.joints.len(), m.frames.len()), (2, 36, 1));
    // (as it is in the picture: down is down)
    let p = m.pose(0);
    assert!(p[0][1] < p[10][1] && p[2][0] < p[5][0] && p[18][0] > p[0][0], "{:?}", &p[..18]);
    // a video's: a list of them
    let moving = json!((0..10).map(|k| json!({"people": [{"pose_keypoints_2d": standing(k as f32 * 5.0)}]})).collect::<Vec<_>>());
    assert_eq!(pose::json(&moving, false).unwrap().frames.len(), 10);
    // COCO's annotations, MediaPipe's landmarks, somebody's hands
    let coco = json!({"annotations": [{"image_id": 1, "keypoints": standing(0.0)[..51].to_vec()}]});
    assert_eq!(pose::json(&coco, false).unwrap().joints.len(), 17);
    let media = json!({"pose_landmarks": [(0..33).map(|i| json!({"x": 0.3 + 0.01 * i as f32, "y": 0.02 * i as f32, "z": 0.0, "visibility": 0.9})).collect::<Vec<_>>()]});
    assert_eq!(pose::json(&media, false).unwrap().joints.len(), 33);
    // plain lists only where they were said to be one
    let list = json!(standing(0.0).chunks(3).map(<[f32]>::to_vec).collect::<Vec<_>>());
    assert!(pose::json(&list, true).is_some());
    for no in [json!([1, 2, 3]), json!({"a": [[1, 2], [3, 4]]}), json!([]), json!({"people": "none"}), json!([[0.1, 0.2, 0.3], [0.1, 0.2, 0.3]]), json!({"choices": [{"message": {"content": "hi"}}]}), json!({"embedding": [0.1, 0.2]})] {
        assert!(pose::json(&no, false).is_none(), "{no}");
    }
}

#[test]
fn movements_of_other_kinds() {
    // SMPL's turns: the left shoulder lifted (about Z, by a quarter)
    let mut turns = vec![0f32; 3 * 72];
    (0..3).for_each(|t| turns[t * 72 + 16 * 3 + 2] = std::f32::consts::FRAC_PI_2 * t as f32 / 2.0);
    let poses = numbers("<f4", "3, 72", turns.iter().flat_map(|v| v.to_le_bytes()).collect());
    let rate = numbers("<f8", "", 60f64.to_le_bytes().to_vec());
    let b = zip::write(&[("poses.npy", &poses), ("mocap_framerate.npy", &rate)]);
    let m = pose::read(&b, "npz").unwrap();
    assert_eq!((m.joints.len(), m.frames.len()), (24, 3));
    assert!((m.step - 1.0 / 60.0).abs() < 1e-9);
    let (a, z) = (m.pose(0), m.pose(2));
    assert!(a[20][0] - a[16][0] > 0.4 && z[20][1] - z[16][1] > 0.4, "{:?} {:?}", a[20], z[20]);
    // joints as places
    let places: Vec<u8> = (0..2 * 22 * 3).flat_map(|i| (i as f32 * 0.01).to_le_bytes()).collect();
    assert_eq!(pose::read(&numbers("<f4", "2, 22, 3", places), "npy").unwrap().frames.len(), 2);
    assert!(pose::read(&numbers("<f4", "4, 8", vec![0; 128]), "npy").is_err());

    let m = pose::read(&small_vmd(), "vmd").unwrap();
    assert_eq!(m.frames.len(), 31);
    assert!(m.pose(30)[0][1] > m.pose(0)[0][1] + 0.1);
    let m = pose::read(&small_c3d(), "c3d").unwrap();
    assert_eq!((m.joints.len(), m.frames.len()), (2, 3));
    let m = pose::read(TRC.as_bytes(), "trc").unwrap();
    assert_eq!((m.joints[1].name.as_str(), m.frames.len()), ("B", 2));
    assert!((m.step - 0.02).abs() < 1e-9 && (m.pose(1)[1][1] - m.pose(1)[0][1] - 1.0).abs() < 1e-3);
    assert_eq!(pose::read(&small_glb(), "vrma").unwrap().frames.len(), 31);
}

#[test]
fn a_model_in_a_zip() {
    let obj = b"mtllib m.mtl\nv 0 0 0\nv 1 0 0\nv 1 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nusemtl a\nf 1/1 2/2 3/3\n";
    let mut png = Vec::new();
    image::RgbaImage::from_pixel(2, 2, image::Rgba([9, 8, 7, 255])).write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png).unwrap();
    let b = zip::write(&[("out/readme.txt", b"hi"), ("out/a.obj", obj), ("out/m.mtl", b"newmtl a\nmap_Kd tex/t.png\n"), ("out/tex/t.png", &png)]);
    let path = std::env::temp_dir().join(format!("korat-kinds-{}-model.zip", std::process::id()));
    std::fs::write(&path, b).unwrap();
    let s = load(&path).unwrap();
    assert_eq!((s.faces(), s.images.len(), s.materials[0].base_tex), (1, 1, Some(0)));
    std::fs::write(&path, zip::write(&[("a.txt", b"hi")])).unwrap();
    assert!(load(&path).is_err_and(|e| e.contains("ZIP")));
    let _ = std::fs::remove_file(path);
}

/// A small file of every kind that is read here, to break.
pub fn all_kinds() -> Vec<(&'static str, Vec<u8>)> {
    let ball = shapes::shape(1, [1.0, 1.0, 1.0], 8);
    vec![
        ("fbx", FBX.as_bytes().to_vec()),
        ("fbx", fbx::tests::packed(FBX.as_bytes())),
        ("glb", small_glb()),
        ("glb", gltf::write(&ball)),
        ("usda", USDA.as_bytes().to_vec()),
        ("usdz", zip::write(&[("a.usda", USDA.as_bytes())])),
        ("dae", DAE.as_bytes().to_vec()),
        ("3ds", small_3ds()),
        ("obj", b"v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\n".to_vec()),
        ("off", b"OFF\n3 1 0\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n".to_vec()),
        ("ksplat", small_ksplat(0, 40)),
        ("ksplat", small_ksplat(1, 40)),
        ("spz", small_spz4(40)),
        ("sog", small_sog(3)),
        ("vmd", small_vmd()),
        ("c3d", small_c3d()),
        ("trc", TRC.as_bytes().to_vec()),
        ("npy", numbers("<f4", "2, 22, 3", vec![0; 528])),
        ("npz", zip::write(&[("poses.npy", &numbers("<f4", "2, 72", vec![0; 576]))])),
        ("json", json!({"people": [{"pose_keypoints_2d": standing(0.0)}]}).to_string().into_bytes()),
        ("bvh", b"HIERARCHY\nROOT a\n{\nOFFSET 0 0 0\nCHANNELS 3 Zrotation Xrotation Yrotation\nEnd Site\n{\nOFFSET 0 1 0\n}\n}\nMOTION\nFrames: 1\nFrame Time: 0.03\n0 0 0\n".to_vec()),
    ]
}

/// Whatever is broken in a file of any kind, reading it ends, soon, with an error or a model.
#[test]
fn broken_kinds_end() {
    // (another number: other breaks)
    let mut dice = fastrand::Rng::with_seed(std::env::var("KORAT_DICE").ok().and_then(|v| v.parse().ok()).unwrap_or(11));
    for (ext, good) in all_kinds() {
        let began = std::time::Instant::now();
        for k in 0..260 {
            let mut b = good.clone();
            match k {
                // (cut short; numbers made large, small, others; a piece twice)
                0..60 => b.truncate(good.len() * k / 60),
                60..200 => {
                    for _ in 0..=k % 5 {
                        let at = dice.usize(..b.len());
                        b[at] = [0, 0xFF, 0x7F, 0x80, dice.u8(..)][dice.usize(..5)];
                    }
                }
                200..240 => {
                    let at = dice.usize(..b.len().saturating_sub(4).max(1));
                    b[at..].iter_mut().take(4).for_each(|v| *v = 0xFF);
                }
                _ => {
                    let at = dice.usize(..b.len());
                    let piece = b[at..(at + 40).min(good.len())].to_vec();
                    b.splice(at..at, piece);
                }
            }
            if let Ok(s) = from_bytes(&b, ext, &none) {
                raster::render(&s, &View::default(), 16, 16);
            }
            if let Ok(s) = splat::from_bytes(&b, ext) {
                splat::render(&s, &View::default(), 16, 16);
            }
            if let Ok(m) = pose::read(&b, ext).and_then(motion::Motion::checked) {
                motion::render(&m, 0.0, &View::default(), 16, 16);
            }
        }
        println!("{ext} {:?}", began.elapsed());
        assert!(began.elapsed().as_secs() < 60, "{ext}");
    }
}

/// SAM 3D Body's numbers as the backend gives them: seventy points before a camera whose Y is down, standing people with their hands.
#[test]
fn seventy_points_are_a_body() {
    let mut p = vec![[0.0f64, 0.0, 3.0]; 70];
    for (i, y) in [(0, -0.7), (69, -0.5), (5, -0.45), (6, -0.45), (9, 0.0), (10, 0.0), (11, 0.4), (12, 0.4), (13, 0.8), (14, 0.8)] {
        p[i][1] = y;
    }
    let v = json!({"fps": 24.0, "frames": [{"people": [{"id": 0, "keypoints_3d": p, "keypoints_2d": [[1.0, 2.0]]}]}, {"people": []}]});
    let m = pose::json(&v, false).unwrap();
    assert_eq!((m.joints.len(), m.bones.len(), m.frames.len(), m.flat), (70, 24 + 40, 2, false));
    assert!(m.bones.iter().flatten().all(|i| *i < 70) && m.frames[0][69][1] > m.frames[0][13][1], "its head is up");
    assert!(m.joints[62].side == 1 && m.joints[41].side == 2 && m.joints[50].small);
}

/// A file with two movements, one keyed with slopes, one in steps, a bone that hangs from another that is written behind it, and a mesh bound lying down.
pub(super) fn a_rigged_glb() -> Vec<u8> {
    use super::bones::*;
    let mut s = shapes::shape(0, [0.4, 2.0, 0.4], 4);
    s.materials = vec![Material { name: "skin".into(), base: [0.8, 0.5, 0.3, 1.0], ..Material::default() }];
    s.parts[0].material = Some(0);
    let n = s.parts[0].pos.len();
    let (mut from, mut pulls) = (vec![0u32], Vec::new());
    for p in &s.parts[0].pos {
        let w = (p[1] / 2.0 + 0.5).clamp(0.0, 1.0);
        pulls.extend([(0, 1.0 - w), (1, w)].into_iter().filter(|x| x.1 > 0.0));
        from.push(pulls.len() as u32);
    }
    let whole = [0.0, 0.0, 0.0, 1.0];
    let b = Bones {
        bones: vec![Bone { name: "root".into(), up: None, rest: ([0.0, 1.0, 0.0], whole, [1.0; 3]) }, Bone { name: "tip".into(), up: Some(0), rest: ([0.0, 1.0, 0.0], whole, [1.0; 3]) }],
        skins: vec![vec![(0, moved([0.0, -1.0, 0.0])), (1, moved([0.0, -2.0, 0.0]))]],
        hangs: vec![Some(Hang { skin: 0, from, pulls })],
        clips: vec![
            Clip {
                name: "nod".into(),
                tracks: vec![Track { bone: 1, what: What::Turn, way: Way::Cubic, times: vec![0.0, 0.37], values: vec![[0.0; 4], whole, [0.5, 0.0, 0.0, 0.0], [0.5, 0.0, 0.0, 0.0], [0.6, 0.0, 0.0, 0.8], [0.0; 4]] }],
            },
            Clip { name: "hop".into(), tracks: vec![Track { bone: 0, what: What::Move, way: Way::Step, times: vec![0.0, 0.5, 1.0], values: vec![[0.0, 1.0, 0.0, 0.0], [0.0, 1.5, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]] }] },
        ],
    };
    assert_eq!(b.hangs[0].as_ref().unwrap().from.len(), n + 1);
    gltf::write_with(&s, Some(&b))
}

#[test]
fn bones_come_back_key_by_key() {
    use super::bones::*;
    let glb = a_rigged_glb();
    let (s, b) = gltf::apart(&glb, &none).unwrap();
    let b = b.unwrap().checked(&s.parts).unwrap();
    assert_eq!((b.bones.len(), b.skins.len(), b.clips.len()), (2, 1, 2));
    assert_eq!((b.clips[0].name.as_str(), b.clips[0].tracks[0].way, b.clips[0].tracks[0].times.clone()), ("nod", Way::Cubic, vec![0.0, 0.37]));
    assert_eq!(b.clips[0].tracks[0].values[4], [0.6, 0.0, 0.0, 0.8]);
    assert_eq!(b.clips[1].tracks[0].way, Way::Step);
    assert!(b.fits(&s));
    // written again, it is the same file
    assert!(gltf::write_with(&s, Some(&b)) == glb);
    // ... and moves as the file does for one that reads it moment by moment
    let r = gltf::rig(&glb, &none, true).unwrap();
    for at in [0usize, 3, 7, 11] {
        let (x, y) = (r.scene(Some(at)), b.posed(&s, Some((&b.clips[0], at as f32 / 30.0))));
        assert!(x.parts[0].pos.iter().zip(&y.parts[0].pos).all(|(a, b)| is(*a, *b)), "{at}");
        assert!(x.parts[0].normals.iter().zip(&y.parts[0].normals).all(|(a, b)| is(*a, *b)), "{at}");
    }
    // as it stands: the mesh as it was bound
    assert!(b.posed(&s, None).parts[0].pos.iter().zip(&s.parts[0].pos).all(|(a, b)| is(*a, *b)));
    // moved together with its mesh, it moves as it did, elsewhere
    let m = times(&moved([3.0, 0.0, -1.0]), &times(&about(0, 90.0), &scaled([2.0; 3])));
    let (mut s2, mut b2) = (s.clone(), b.clone());
    ops::transform(&mut s2, &m);
    b2.placed(&m);
    let b2 = b2.checked(&s2.parts).unwrap();
    let (x, y) = (b.posed(&s, Some((&b.clips[0], 0.2))), b2.posed(&s2, Some((&b2.clips[0], 0.2))));
    assert!(x.parts[0].pos.iter().zip(&y.parts[0].pos).all(|(a, b)| is(point(&m, *a), *b)));
}

#[test]
fn what_hangs_from_a_moving_node_moves_with_it() {
    let (s, b) = gltf::apart(&small_glb(), &none).unwrap();
    let b = b.unwrap().checked(&s.parts).unwrap();
    assert_eq!((b.bones.len(), b.clips.len(), b.clips[0].tracks[0].times.clone()), (1, 1, vec![0.0, 1.0]));
    assert!(is(b.posed(&s, Some((&b.clips[0], 0.25))).parts[0].pos[0], add(s.parts[0].pos[0], [0.0, 0.5, 0.0])));
    // a model nothing moves has none
    assert!(gltf::apart(&gltf::write(&s), &none).unwrap().1.is_none());
}

#[test]
fn an_fbx_taken_apart() {
    let r = fbx::rig(FBX.as_bytes(), &none, true).unwrap();
    let (s, b) = super::bones::of(&r, &r.nodes.iter().map(|n| super::bones::stand(&n.rest)).collect::<Vec<_>>(), None);
    let b = b.unwrap().checked(&s.parts).unwrap();
    let clip = &b.clips[0];
    for at in [0usize, 10, 30] {
        let (x, y) = (r.scene(Some(at)), b.posed(&s, Some((clip, at as f32 / 30.0))));
        assert!(x.parts.iter().zip(&y.parts).all(|(x, y)| x.pos.iter().zip(&y.pos).all(|(a, b)| is(*a, *b))), "{at}: {:?} {:?}", x.parts[0].pos, y.parts[0].pos);
    }
}

fn on_disk(name: &str, bytes: &[u8]) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("korat-four-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join(name);
    std::fs::write(&p, bytes).unwrap();
    p
}

/// A model of two materials, one with a texture and a normal map, one with a colour; its first part moves.
pub(crate) fn dressed_glb() -> Vec<u8> {
    let (mut s, b) = gltf::apart(&a_rigged_glb(), &none).unwrap();
    let mut b = b.unwrap();
    let picture = |c: u8| image::RgbaImage::from_fn(16, 16, |x, y| image::Rgba([c, (x * 16) as u8, (y * 16) as u8, 255]));
    s.images = vec![std::sync::Arc::new(Tex::png("skin", &picture(200))), std::sync::Arc::new(Tex::png("bumps", &picture(128)))];
    (s.materials[0].base_tex, s.materials[0].normal_tex, s.materials[0].roughness) = (Some(0), Some(1), 0.35);
    s.materials.push(Material { name: "unused".into(), ..Material::default() });
    s.materials.push(Material { name: "hat".into(), base: [0.123, 0.456, 0.789, 1.0], ..Material::default() });
    let mut hat = shapes::shape(0, [0.2, 0.2, 0.2], 4).parts.remove(0);
    (hat.name, hat.material) = ("hat".into(), Some(2));
    s.parts.push(hat);
    b.hangs.push(None);
    gltf::write_with(&s, Some(&b))
}

#[test]
fn a_model_is_four_kinds_of_data_and_one_again() {
    let glb = dressed_glb();
    let path = on_disk("dressed.glb", &glb);
    let four = four::apart(&path).unwrap();
    // (a material nothing has is none)
    assert_eq!((four.textures.len(), four.normals.len(), four.materials.clone()), (2, 2, vec![Some(0), Some(2)]));
    assert_eq!((four.textures[0].img.dimensions(), four.textures[1].img.dimensions()), ((16, 16), (four::PLAIN, four::PLAIN)));
    assert_eq!(four.normals[1].img.get_pixel(0, 0).0, four::FLAT);
    // the mesh alone has neither, and the rest of its materials
    assert!(four.mesh.materials.iter().all(|m| m.base_tex.is_none() && m.normal_tex.is_none()));
    assert_eq!((four.mesh.materials[0].roughness, four.mesh.materials[0].base, four.mesh.materials[1].base), (0.35, [0.8, 0.5, 0.3, 1.0], [1.0; 4]));
    let note = json!({"x": 1});
    let mesh = on_disk("mesh.glb", &gltf::write_noted(&four.mesh, None, &note));
    let rig = on_disk("rig.glb", &gltf::write_with(&four.mesh, four.bones.as_ref()));
    assert_eq!((gltf::note(&mesh), gltf::note(&rig)), (Some(note), None));
    let tex = |p: &[four::Picture]| -> Vec<std::sync::Arc<Tex>> { p.iter().map(|p| p.came.clone().unwrap_or_else(|| std::sync::Arc::new(Tex::png("plain", &p.img)))).collect() };
    let (s, b) = four::whole(&mesh, &tex(&four.textures), &tex(&four.normals), Some(&rig)).unwrap();
    // as it was: the colour to the last bit, the pictures' files as they came
    let had = gltf::apart(&glb, &none).unwrap();
    assert_eq!((s.materials[0].clone(), s.materials[1].clone()), (had.0.materials[0].clone(), had.0.materials[2].clone()));
    assert!(s.materials[0].base_tex.is_some_and(|i| s.images[i].bytes == had.0.images[0].bytes) && s.materials[0].normal_tex.is_some_and(|i| s.images[i].bytes == had.0.images[1].bytes));
    assert_eq!((&s.parts[0].pos, &s.parts[1].pos), (&had.0.parts[0].pos, &had.0.parts[1].pos));
    assert_eq!(b, had.1);
    // the mesh alone: no picture, no bones
    let (s, b) = four::whole(&mesh, &[], &[], None).unwrap();
    assert!(b.is_none() && s.materials.iter().all(|m| m.texs().iter().all(Option::is_none)));
    // a mesh with other vertices of the same shape hangs from the same bones, another shape from none
    let (mut fine, bones) = gltf::apart(&glb, &none).unwrap();
    simplify::simplify(&mut fine, 14, false);
    let other = on_disk("fewer.glb", &gltf::write(&fine));
    let (s, b) = four::whole(&other, &[], &[], Some(&rig)).unwrap();
    let (b, bones) = (b.unwrap(), bones.unwrap());
    let top = |s: &Scene| s.parts[0].pos.iter().fold(f32::MIN, |a, p| a.max(p[2]));
    let (x, y) = (b.posed(&s, Some((&b.clips[0], 0.37))), bones.posed(&had.0, Some((&bones.clips[0], 0.37))));
    assert!((top(&x) - top(&y)).abs() < 1e-3, "{} {}", top(&x), top(&y));
    let ball = on_disk("ball.glb", &gltf::write(&shapes::shape(1, [9.0, 1.0, 1.0], 8)));
    assert!(four::whole(&ball, &[], &[], Some(&rig)).err().unwrap().contains("骨骼动画是另一个网格的"));
}

#[test]
fn other_pictures_on_a_file_that_stays_as_it_is() {
    let glb = dressed_glb();
    let red = Tex::png("red", &image::RgbaImage::from_fn(8, 8, |x, _| image::Rgba([255, x as u8, 0, 255])));
    let made = gltf::repainted(&glb, &[(0, false, gltf::Paint::With(&red)), (2, false, gltf::Paint::With(&red)), (0, true, gltf::Paint::Colour([1.0; 4]))]).unwrap();
    let ((a, ab), (b, bb)) = (gltf::apart(&glb, &none).unwrap(), gltf::apart(&made, &none).unwrap());
    let shows = |s: &Scene, m: usize| s.materials[m].base_tex.map(|i| s.images[i].image().unwrap().get_pixel(3, 0).0);
    assert_eq!((shows(&b, 0), shows(&b, 2), b.materials[0].normal_tex), (Some([255, 3, 0, 255]), Some([255, 3, 0, 255]), None));
    // (the colour it had tints a picture that was there already; one that takes the colour's place is seen as it is)
    assert_eq!((b.materials[0].base, b.materials[2].base, b.materials[0].roughness), ([0.8, 0.5, 0.3, 1.0], [1.0; 4], 0.35));
    assert!(a.parts == b.parts && ab == bb);
    // a colour in a picture's place
    let made = gltf::repainted(&glb, &[(0, false, gltf::Paint::Colour([0.0, 1.0, 0.0, 1.0]))]).unwrap();
    let c = gltf::apart(&made, &none).unwrap().0;
    assert_eq!((c.materials[0].base_tex, c.materials[0].base), (None, [0.0, 1.0, 0.0, 1.0]));
    assert!(gltf::repainted(&small_glb(), &[]).is_none());
}
