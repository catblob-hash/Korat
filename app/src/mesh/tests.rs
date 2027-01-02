use image::{Rgba, RgbaImage};

use super::math::*;
use super::raster::render;
use super::*;

fn none(_: &str) -> Option<Vec<u8>> {
    None
}
fn near(a: f64, b: f64, by: f64) -> bool {
    (a - b).abs() <= by
}

/// Two boxes of two materials, one with a picture.
fn two() -> Scene {
    let mut a = shapes::shape(0, [1.0, 2.0, 0.5], 4);
    a.materials = vec![Material { name: "pic".into(), base_tex: Some(0), roughness: 0.4, ..Material::default() }];
    let checks = RgbaImage::from_fn(16, 8, |x, y| if (x / 4 + y / 4) % 2 == 0 { Rgba([200, 40, 30, 255]) } else { Rgba([240, 230, 210, 255]) });
    a.images = vec![std::sync::Arc::new(Tex::png("checks", &checks))];
    a.parts[0].material = Some(0);
    a.parts[0].name = "box".into();
    let mut b = shapes::shape(0, [1.0, 1.0, 1.0], 4);
    b.materials = vec![Material { name: "red & metal".into(), base: [0.5, 0.1, 0.1, 1.0], metallic: 1.0, roughness: 0.25, ..Material::default() }];
    b.parts[0].material = Some(0);
    ops::transform(&mut b, &moved([2.0, 0.0, 0.0]));
    ops::merge(&[a, b])
}

#[test]
fn glb_keeps_materials_and_pictures() {
    let s = two();
    let b = gltf::write(&s);
    let t = from_bytes(&b, "glb", &none).unwrap();
    assert_eq!((t.parts.len(), t.materials.len(), t.images.len()), (2, 2, 1));
    assert_eq!(t.materials[1].base, [0.5, 0.1, 0.1, 1.0]);
    assert_eq!((t.materials[1].metallic, t.materials[1].roughness, t.materials[0].base_tex), (1.0, 0.25, Some(0)));
    assert_eq!(t.images[0].bytes, s.images[0].bytes);
    assert_eq!(t.parts.iter().map(|p| (&p.pos, &p.uv, &p.tris)).collect::<Vec<_>>(), s.parts.iter().map(|p| (&p.pos, &p.uv, &p.tris)).collect::<Vec<_>>());
    assert_eq!(gltf::write(&t), b, "written again it is the same file");
}

#[test]
fn gltf_places_its_nodes() {
    // (one triangle in a buffer of its own, turned and moved by its node, its parent twice as large)
    let mut b: Vec<u8> = Vec::new();
    for v in [[0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]].iter().flatten() {
        b.extend(v.to_le_bytes());
    }
    let json = |uri: &str| {
        format!(
            r#"{{"asset":{{"version":"2.0"}},"scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"scale":[2,2,2],"children":[1]}},{{"mesh":0,"translation":[1,0,0],"rotation":[0,0,0.70710678,0.70710678]}}],
            "meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}}}}]}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}}],"bufferViews":[{{"buffer":0,"byteLength":36}}],"buffers":[{{"byteLength":36,"uri":"{uri}"}}]}}"#
        )
    };
    let s = from_bytes(json("my%20mesh.bin").as_bytes(), "gltf", &|n| (n == "my mesh.bin").then(|| b.clone())).unwrap();
    let want = [[2.0, 0.0, 0.0], [2.0, 2.0, 0.0], [0.0, 0.0, 0.0]];
    for (p, w) in s.parts[0].pos.iter().zip(want) {
        assert!(len(sub(*p, w)) < 1e-5, "{p:?} {w:?}");
    }
    assert!(from_bytes(json("gone.bin").as_bytes(), "gltf", &none).is_err_and(|e| e.contains("gone.bin")));
    let draco = json("x").replace(r#"{"asset""#, r#"{"extensionsRequired":["KHR_draco_mesh_compression"],"asset""#);
    assert!(from_bytes(draco.as_bytes(), "gltf", &none).is_err_and(|e| e.contains("Draco")));
    assert!(from_bytes(b"BLENDER-v300", "blend", &none).is_err_and(|e| e.contains("GLB")));
}

#[test]
fn every_format_there_and_back() {
    let s = two();
    let was = ops::info(&s);
    for f in FORMATS {
        let files = match f {
            "obj" => obj::write(&s, "it"),
            "glb" => vec![(String::new(), gltf::write(&s))],
            "stl" => vec![(String::new(), stl::write(&s))],
            "ply" => vec![(String::new(), ply::write(&s))],
            _ => vec![(String::new(), mf3::write(&s))],
        };
        let t = from_bytes(&files[0].1, f, &|n| files.iter().find(|x| x.0 == n).map(|x| x.1.clone())).unwrap_or_else(|e| panic!("{f}: {e}"));
        let i = ops::info(&t);
        assert_eq!((i.faces, i.vertices, i.pieces, i.open), (was.faces, was.vertices, was.pieces, 0), "{f}");
        assert!(len(sub(i.size, was.size)) < 1e-5 && near(i.volume, was.volume, 1e-4), "{f}: {i:?} {was:?}");
        assert!(t.parts.iter().all(|p| p.normals.len() == p.pos.len()), "{f}");
        if f == "obj" {
            assert_eq!((t.materials.len(), t.images.len(), t.materials[1].roughness), (2, 1, 0.25));
            assert_eq!(t.parts[0].uv.len(), t.parts[0].pos.len());
        }
        if f == "3mf" {
            assert!(near(f64::from(t.materials[1].base[0]), 0.5, 0.01));
        }
        if f == "ply" {
            assert!(t.parts[0].colors.iter().any(|c| c[0] > 0.45 && c[1] < 0.03), "the picture's red at some vertex");
        }
    }
}

#[test]
fn text_formats() {
    let stl = "solid x\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 10 0 0\nvertex 0 10 0\nendloop\nendfacet\nendsolid x\n";
    let s = from_bytes(stl.as_bytes(), "stl", &none).unwrap();
    assert!(len(sub(s.bounds().size(), [0.01, 0.0, 0.01])) < 1e-6);
    let obj = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0.5 0.2 0\nf -5 -4 -3 -2\nf 1/1 2 3\n";
    assert_eq!(from_bytes(obj.as_bytes(), "obj", &none).unwrap().faces(), 3);
    // (a hollow face: cut by ears, its area whole)
    let hollow = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0.5 0.2 0\nv 0 1 0\nf 1 2 3 4 5\n";
    let i = ops::info(&from_bytes(hollow.as_bytes(), "obj", &none).unwrap());
    assert!(i.faces == 3 && near(i.area, 0.6, 1e-5), "{i:?}");
    let off = "OFF\n# a note\n4 2 0\n0 0 0\n1 0 0\n1 1 0\n0 1 0\n3 0 1 2\n3 0 2 3 255 0 0\n";
    assert_eq!(from_bytes(off.as_bytes(), "off", &none).unwrap().faces(), 2);
    let ply = "ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n0 0 0 255 0 0\n1 0 0 0 255 0\n0 1 0 0 0 255\n3 0 1 2\n";
    let s = from_bytes(ply.as_bytes(), "ply", &none).unwrap();
    assert_eq!((s.faces(), s.parts[0].colors[1]), (1, [0.0, 1.0, 0.0, 1.0]));
    for (b, f) in [("", "obj"), ("ply\n", "ply"), ("OFF 3 1", "off"), ("glTF\x02\0\0\0", "glb"), ("PK", "3mf"), ("{}", "gltf"), ("v 0 0 0\nf 1 2 9", "obj")] {
        assert!(from_bytes(b.as_bytes(), f, &none).is_err(), "{f}");
    }
}

#[test]
fn shapes_are_closed_and_face_out() {
    use std::f64::consts::PI;
    for (k, (volume, by)) in [(1.0, 1e-6), (PI / 6.0, 0.01), (PI / 4.0, 0.01), (PI / 12.0, 0.01), (2.0 * PI * PI * 0.375 * 0.125 * 0.125, 0.01)].into_iter().enumerate() {
        let s = shapes::shape(k, [1.0, if k == 4 { 0.25 } else { 1.0 }, 1.0], 96);
        let i = ops::info(&s);
        assert_eq!((i.open, i.pieces), (0, 1), "{}", shapes::SHAPES[k]);
        assert!(near(i.volume, volume, by), "{}: {} {volume}", shapes::SHAPES[k], i.volume);
        assert!(s.bounds().lo[1].abs() < 1e-5);
        for p in &s.parts {
            for t in &p.tris {
                let [a, b, c] = t.map(|i| p.pos[i as usize]);
                let n = cross(sub(b, a), sub(c, a));
                assert!(t.iter().all(|i| dot(n, p.normals[*i as usize]) > 0.0), "{}", shapes::SHAPES[k]);
            }
        }
    }
}

#[test]
fn fewer_faces() {
    let ball = shapes::shape(1, [1.0; 3], 128);
    let mut s = ball.clone();
    simplify::simplify(&mut s, 1000, true);
    let i = ops::info(&s);
    assert!(i.faces <= 1000 && i.faces > 900 && i.open == 0, "{i:?}");
    assert!(near(i.volume, std::f64::consts::PI / 6.0, 0.012), "{i:?}");
    // (its UV seam still runs where it ran)
    assert!(s.parts[0].uv.iter().any(|u| u[0] == 0.0) && s.parts[0].uv.iter().any(|u| u[0] == 1.0));
    // a flat sheet with a hole keeps its outline
    let mut flat = Part::default();
    for y in 0..=20u32 {
        for x in 0..=20u32 {
            flat.pos.push([x as f32, y as f32, 0.0]);
        }
    }
    for y in 0..20u32 {
        for x in (0..20u32).filter(|x| !((8..12).contains(x) && (8..12).contains(&y))) {
            let a = y * 21 + x;
            flat.tris.extend([[a, a + 1, a + 22], [a, a + 22, a + 21]]);
        }
    }
    let mut s = Scene::of(flat);
    let area = ops::info(&s).area;
    simplify::simplify(&mut s, 16, true);
    let i = ops::info(&s);
    assert!(near(i.area, area, 1e-3) && i.faces <= 24, "{i:?} {area}");
    // two materials: the line between them stays closed
    let mut s = two();
    simplify::simplify(&mut s, 12, false);
    assert_eq!(s.parts.len(), 2);
}

#[test]
fn mends() {
    let mut s = shapes::shape(1, [1.0; 3], 24);
    let whole = ops::info(&s);
    let p = &mut s.parts[0];
    let gone = p.tris.len() / 2;
    p.tris.remove(gone);
    p.tris[3].swap(0, 1);
    p.tris[40].swap(0, 1);
    p.tris.push(p.tris[7]);
    let mut bit = shapes::shape(0, [0.01; 3], 4);
    ops::transform(&mut bit, &moved([3.0, 0.0, 0.0]));
    let mut s = ops::merge(&[s, bit]);
    let done = ops::repair(&mut s, 0.03, 30);
    let i = ops::info(&s);
    assert_eq!((i.faces, i.open, i.pieces, done.filled, done.turned), (whole.faces, 0, 1, 1, 2), "{done:?} {i:?}");
    assert!(near(i.volume, whole.volume, 1e-3));
}

#[test]
fn smooths_and_normals() {
    let mut s = shapes::shape(1, [1.0; 3], 48);
    let v = ops::info(&s).volume;
    ops::smooth(&mut s, 0.8, 20);
    let i = ops::info(&s);
    assert!(near(i.volume, v, v * 0.03) && i.open == 0, "it keeps its size: {} {v}", i.volume);
    let mut c = shapes::shape(0, [1.0; 3], 4);
    ops::creased(&mut c.parts[0], 180.0);
    let n = c.parts[0].normals[0];
    assert!(near(f64::from(n[0].abs()), 0.577, 0.01), "smooth all over: the corner's middle {n:?}");
    ops::creased(&mut c.parts[0], 30.0);
    assert!(c.parts[0].normals.iter().all(|n| n.iter().filter(|v| v.abs() > 0.99).count() == 1));
    ops::flip(&mut c.parts[0]);
    assert!(ops::info(&c).volume < 0.0);
}

#[test]
fn parts_and_pieces() {
    let s = two();
    assert_eq!(ops::by_part(&s).iter().map(|s| (s.faces(), s.materials.len(), s.images.len())).collect::<Vec<_>>(), [(12, 1, 1), (12, 1, 0)]);
    assert_eq!(ops::by_piece(&s, 0.0).len(), 2);
    let mut s = two();
    ops::normalize(&mut s, 4.0, 3, true);
    let b = s.bounds();
    assert!(near(f64::from(b.size()[0]), 4.0, 1e-5) && b.lo[1].abs() < 1e-6 && b.middle()[0].abs() < 1e-5);
}

#[test]
fn from_masks_and_heights() {
    // (a ring: one hole)
    let m = image::GrayImage::from_fn(64, 64, |x, y| {
        let d = (x as f32 - 31.5).hypot(y as f32 - 31.5);
        image::Luma([if (12.0..28.0).contains(&d) { 255 } else { 0 }])
    });
    let s = shapes::extrude(&m, 1.0, 0.1, 0.5).unwrap();
    let i = ops::info(&s);
    let area = std::f64::consts::PI * (28.0f64.powi(2) - 12.0f64.powi(2)) / 64.0 / 64.0;
    assert!(i.open == 0 && i.pieces == 1 && near(i.volume, area * 0.1, area * 0.003), "{i:?} {}", area * 0.1);
    // (a frame with a flower with a hole with a dot in it, whose outlines have corners in a line)
    let m = image::GrayImage::from_fn(128, 128, |x, y| {
        let (dx, dy) = (x as f32 - 64.0, y as f32 - 64.0);
        let (r, star) = (dx.hypot(dy), 40.0 + 20.0 * (dy.atan2(dx) * 5.0).cos());
        let frame = dx.abs() < 60.0 && dy.abs() < 60.0 && (dx.abs() > 53.0 || dy.abs() > 53.0);
        image::Luma([if (r < star && r > 14.0) || r < 7.0 || frame { 255 } else { 0 }])
    });
    let white = m.pixels().filter(|p| p[0] > 0).count() as f64 / 128.0 / 128.0;
    let i = ops::info(&shapes::extrude(&m, 1.0, 1e-4, 0.4).unwrap());
    assert!(i.open == 0 && near(i.volume, white * 1e-4, white * 3e-6) && near(i.area, white * 2.0, white * 0.04), "{i:?} {white}");
    assert!(shapes::extrude(&image::GrayImage::new(8, 8), 1.0, 0.1, 0.5).is_err());
    let g = image::GrayImage::from_fn(40, 20, |x, _| image::Luma([(x * 6) as u8]));
    let s = shapes::relief(&g, 1.0, 0.2, 0.05, 64);
    let i = ops::info(&s);
    assert!(i.open == 0 && i.volume > 0.05 * 0.5 && near(f64::from(i.size[1]), 0.5, 1e-5), "{i:?}");
}

#[test]
fn pictures() {
    let ball = shapes::shape(1, [1.0; 3], 64);
    let front = View { yaw: 0.0, pitch: 0.0, zoom: 1.0, shade: Shade::Mask, flat: true, ..View::default() };
    let p = render(&ball, &front, 64, 48);
    assert_eq!((p.dimensions(), p.get_pixel(32, 24)[3], p.get_pixel(1, 1)[3]), ((64, 48), 255, 0));
    let n = render(&ball, &View { shade: Shade::Normal, ..front }, 65, 65);
    let c = n.get_pixel(32, 32);
    assert!(c[0].abs_diff(128) < 4 && c[1].abs_diff(128) < 4 && c[2] > 250, "{c:?}");
    assert!(n.get_pixel(44, 32)[0] > 150 && n.get_pixel(32, 20)[1] > 150);
    let d = render(&ball, &View { shade: Shade::Depth, ..front }, 65, 65);
    assert!(d.get_pixel(32, 32)[0] > d.get_pixel(44, 32)[0]);
    // (from its right one sees what is at +X)
    let mut s = two();
    s.materials[1].metallic = 0.0;
    let p = render(&s, &View { yaw: 90.0, shade: Shade::Textured, ..front }, 64, 64);
    let c = p.get_pixel(32, 40);
    assert!(c[0] > c[1] + 40, "the red box is in front: {c:?}");
    assert_eq!(render(&s, &View::default(), 100, 80), render(&s, &View::default(), 100, 80));
}

/// Splats on a ball, coloured by where they are.
pub fn cloud(n: usize) -> splat::Splats {
    let mut s = splat::Splats { bands: 3, ..Default::default() };
    for i in 0..n {
        let y = 1.0 - 2.0 * (i as f32 + 0.5) / n as f32;
        let (sn, c) = (i as f32 * 2.399_963).sin_cos();
        let r = (1.0 - y * y).sqrt();
        s.pos.push([sn * r, y, c * r]);
        let d = 2.2 / (n as f32).sqrt();
        s.size.push([d, d, d * 0.2]);
        s.turn.push([0.0, 0.0, 0.0, 1.0]);
        s.color.push([sn * r * 0.4 + 0.5, y * 0.4 + 0.5, c * r * 0.4 + 0.5, 0.9]);
        s.rest.extend([0.25; 9]);
    }
    s
}

#[test]
fn splats_there_and_back() {
    let s = cloud(500);
    let dir = std::env::temp_dir().join(format!("korat-splat-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for f in splat::FORMATS {
        let path = dir.join(format!("a.{f}"));
        splat::save(&s, &path).unwrap();
        let t = splat::load(&path).unwrap();
        assert_eq!((t.len(), t.bands), (500, if f == "splat" { 0 } else { 3 }), "{f}");
        // (.splat is sorted: its place is found again)
        let i = (0..500).min_by(|a, b| len(sub(t.pos[*a], s.pos[7])).total_cmp(&len(sub(t.pos[*b], s.pos[7])))).unwrap();
        assert!(len(sub(t.pos[i], s.pos[7])) < 1e-3 && len(sub(t.size[i], s.size[7])) < 0.01, "{f}");
        assert!((0..4).all(|c| (t.color[i][c] - s.color[7][c]).abs() < 0.01 && (t.turn[i][c].abs() - s.turn[7][c]).abs() < 0.02), "{f} {:?} {:?}", t.color[i], t.turn[i]);
        if f == "ply" {
            assert!(ply::is_splat(&std::fs::read(&path).unwrap()) && t.rest.iter().all(|v| (v - 0.25).abs() < 1e-6));
        }
    }
    let _ = std::fs::remove_dir_all(dir);
    let p = splat::render(&s, &View { yaw: 0.0, pitch: 0.0, ..View::default() }, 64, 64);
    let c = p.get_pixel(32, 32);
    assert!(c[3] > 200 && c[2] > 200 && p.get_pixel(1, 1)[3] == 0, "the +Z side is blue: {c:?}");
    assert!(p.get_pixel(32, 12)[1] > 170);
}

fn tune() -> Vec<u8> {
    let mut m = midi::Midi { time: (3, 4), tempos: vec![(0.0, 120.0), (1.0, 60.0)], tracks: vec!["piano".into(), "drums".into()], ..Default::default() };
    for (i, k) in [60, 64, 67].into_iter().enumerate() {
        m.notes.push(midi::Note { start: i as f64 * 0.5, end: i as f64 * 0.5 + 0.5, key: k, hard: 0.8, channel: 0, program: 4, track: 0, pan: 0.0 });
    }
    m.notes.push(midi::Note { start: 0.0, end: 0.1, key: 36, hard: 1.0, channel: 9, program: 0, track: 1, pan: 0.0 });
    midi::write(&m)
}

#[test]
fn midi_there_and_back() {
    let b = tune();
    let m = midi::parse(&b).unwrap();
    assert_eq!((m.time, m.notes.len(), m.tempos.len(), m.tracks.contains(&"piano".to_owned())), ((3, 4), 4, 2, true));
    let n = m.notes.iter().find(|n| n.key == 67).unwrap();
    assert!(near(n.start, 1.0, 1e-3) && near(n.end, 1.5, 1e-3) && n.program == 4 && near(f64::from(n.hard), 0.8, 0.01), "{n:?}");
    let up = midi::parse(&midi::moved(&b, 5, 2.0).unwrap()).unwrap();
    let mut keys: Vec<u8> = up.notes.iter().map(|n| n.key).collect();
    keys.sort_unstable();
    assert_eq!(keys, [36, 65, 69, 72], "the drums stay");
    assert!(near(up.length, m.length / 2.0, 1e-3), "{} {}", up.length, m.length);
    assert_eq!((midi::key_name(60), midi::key_name(21)), ("C4".to_owned(), "A0".to_owned()));
    // (running status, a pedal, a note off as a silent note on)
    let raw = b"MThd\0\0\0\x06\0\0\0\x01\0\x60MTrk\0\0\0\x15\x00\x90\x3c\x40\x00\x40\x40\x60\x3c\x00\x00\xb0\x40\x7f\x60\x90\x40\x00\x00\xff\x2f\x00";
    let m = midi::parse(raw).unwrap();
    assert_eq!(m.notes.len(), 2);
    assert!(near(m.notes[0].end, 0.5, 1e-6) && near(m.notes[1].end, 1.0, 1e-6), "{:?}", m.notes);
    let p = midi::render(&m, 200, 80);
    assert_eq!(p.dimensions(), (200, 80));
    assert!(midi::parse(b"nothing").is_err());
}

pub const BVH: &str = "HIERARCHY
ROOT Hips
{
  OFFSET 0 0 0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  JOINT Spine
  {
    OFFSET 0 10 0
    CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT Head
    {
      OFFSET 0 40 0
      CHANNELS 3 Zrotation Xrotation Yrotation
      End Site
      {
        OFFSET 0 18 0
      }
    }
    JOINT LeftArm
    {
      OFFSET 18 34 0
      CHANNELS 3 Zrotation Xrotation Yrotation
      End Site
      {
        OFFSET 45 0 0
      }
    }
    JOINT RightArm
    {
      OFFSET -18 34 0
      CHANNELS 3 Zrotation Xrotation Yrotation
      End Site
      {
        OFFSET -45 0 0
      }
    }
  }
  JOINT LeftLeg
  {
    OFFSET 10 0 0
    CHANNELS 3 Zrotation Xrotation Yrotation
    End Site
    {
      OFFSET 0 -85 0
    }
  }
  JOINT RightLeg
  {
    OFFSET -10 0 0
    CHANNELS 3 Zrotation Xrotation Yrotation
    End Site
    {
      OFFSET 0 -85 0
    }
  }
}
MOTION
Frames: 2
Frame Time: 0.0333333
0 85 0 0 0 0  0 0 0  0 0 0  -70 0 0  70 0 0  0 25 0  0 -25 0
0 85 30 0 0 90  0 0 0  0 0 0  -90 0 0  70 0 0  0 -25 0  0 25 0
";

#[test]
fn motions() {
    let m = motion::parse(BVH).unwrap();
    assert_eq!((m.joints.len(), m.frames.len()), (12, 2));
    let p = m.pose(0);
    assert!(len(sub(p[1], [0.0, 95.0, 0.0])) < 1e-3, "{:?}", p[1]);
    // (turned a quarter about Y: what was at +X is at −Z; the arm then hangs straight down from there)
    let p = m.pose(1);
    let arm = m.joints.iter().position(|j| j.name == "LeftArm").unwrap();
    assert!(len(sub(p[arm], [0.0, 129.0, 12.0])) < 1e-3 && len(sub(p[arm + 1], [0.0, 84.0, 12.0])) < 1e-3, "{:?} {:?}", p[arm], p[arm + 1]);
    let i = motion::render(&m, 0.0, &View { yaw: 0.0, pitch: 5.0, ..View::default() }, 96, 96);
    assert!(i.pixels().filter(|p| p[3] > 0).count() > 200);
    assert!(motion::parse("HIERARCHY\nROOT x\n{").is_err());
}

#[test]
fn zips() {
    let b = zip::write(&[("a/b.txt", b"hello hello hello hello"), ("c", b"")]);
    assert_eq!(zip::read(&b).unwrap(), [("a/b.txt".to_owned(), b"hello hello hello hello".to_vec()), ("c".to_owned(), Vec::new())]);
    assert!(zip::read(&b[..b.len() - 30]).is_err() && zip::read(b"PK").is_err());
}

/// Files that are broken end in an error or a model, never in a wait without end (each of these did once).
#[test]
fn broken_files_end() {
    // (four thousand million vertices that have nothing in them)
    assert!(from_bytes(b"ply\nformat ascii 1.0\nelement vertex 99999999999\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n3 0 1 2\n", "ply", &|_| None).is_err());
    // (points at the end of what a number holds, joined where they are near)
    let far = [[f32::MAX, 0.0, 0.0], [-f32::MAX, 1.0, 0.0], [0.0, f32::MAX, 1.0], [f32::NAN, f32::INFINITY, 0.0]];
    for near in [1e-6, 1.0, 1e32, f32::INFINITY] {
        assert_eq!(ops::places(&far, near).0.len(), 4);
    }
    // (a division of −128 frames a second)
    let mut m = b"MThd\0\0\0\x06\0\0\0\x01\x80\x50MTrk\0\0\0\x04\0\xFF\x2F\0".to_vec();
    let _ = midi::parse(&m);
    m[12] = 0xE7;
    let _ = midi::parse(&m);
}
