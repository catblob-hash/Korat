//! Panoramas (`crate::pano`): what a camera in one sees or the six sides of a cube, such pictures put back into one, and one turned about.

use image::{GrayImage, Rgba32FImage, RgbaImage};
use serde_json::Value;

use super::super::local::{LocalOut, Nums, cyc, imgs_at, imgs_out, mask_out, masks_at, matching, num_of};
use super::super::{Data, Do, Params};
use super::{choice, out};
use crate::light::{Img, Light};
use crate::ops::MAX_SIDE;
use crate::pano::{self, Camera, SIDES, Sight, Turn};

/// One view told by its angles, or the sides of a cube.
pub const VIEWS: &[&str] = &["自定义", "六面图"];

pub fn run(op: Do, nums: &Nums, ins: &[Option<Data>]) -> Result<LocalOut, String> {
    match op {
        Do::PanoView => views(nums, ins),
        Do::PanoJoin => join(nums, ins),
        _ => rotate(nums, ins),
    }
}

fn turn_of(p: &Params) -> Turn {
    Turn::new(num_of(p, "yaw") as f32, num_of(p, "pitch") as f32, num_of(p, "roll") as f32)
}

/// The cameras a node's options tell of.
fn cameras(p: &Params) -> Vec<Camera> {
    if choice(p, "views", VIEWS) == 1 {
        return SIDES.iter().map(|(yaw, pitch)| Camera::new(Turn::new(*yaw, *pitch, 0.0), 90.0)).collect();
    }
    vec![Camera::new(turn_of(p), num_of(p, "fov") as f32)]
}

/// The panoramas and the masks that go with them.
fn wired(ins: &[Option<Data>]) -> Result<(Vec<Img>, Option<Vec<GrayImage>>), String> {
    let all = imgs_at(ins, 0).filter(|v| !v.is_empty()).ok_or("少一张图")?;
    all.iter().try_for_each(|x| pano::checked(x.size()))?;
    Ok((all, masks_at(ins, 1).filter(|v| !v.is_empty())))
}

fn views(nums: &Nums, ins: &[Option<Data>]) -> Result<LocalOut, String> {
    let (all, masks) = wired(ins)?;
    let (mut made, mut along) = (Vec::new(), Vec::new());
    for k in 0..all.len().max(nums.len()).max(masks.as_ref().map_or(0, Vec::len)) {
        let (p, img) = (nums.params(k), cyc(&all, k));
        let mask = masks.as_ref().map(|m| matching(cyc(m, k), img.size())).transpose()?;
        let cube = choice(&p, "views", VIEWS) == 1;
        let side = |k: &str| (num_of(&p, k).max(1.0) as u32).min(MAX_SIDE);
        let (w, h) = if cube { (side("side"), side("side")) } else { (side("width"), side("height")) };
        for cam in cameras(&p) {
            made.push(match img {
                Img::Byte(i) => Img::Byte(pano::seen(i, cam, w, h)),
                Img::Light(l) => Img::Light(Light { img: pano::seen(&l.img, cam, w, h), gain: l.gain }),
            });
            along.extend(mask.as_ref().map(|m| pano::seen(m, cam, w, h)));
        }
    }
    out(vec![imgs_out(made), if along.is_empty() { None } else { mask_out(along) }])
}

fn rotate(nums: &Nums, ins: &[Option<Data>]) -> Result<LocalOut, String> {
    let (all, masks) = wired(ins)?;
    let (mut made, mut along) = (Vec::new(), Vec::new());
    for k in 0..all.len().max(nums.len()).max(masks.as_ref().map_or(0, Vec::len)) {
        let (p, img) = (nums.params(k), cyc(&all, k));
        let (w, h) = img.size();
        let undo = p.get("inverse").and_then(Value::as_bool).unwrap_or(false);
        // (upright and by whole pixels, each stays what it is)
        let by = num_of(&p, "yaw") / 360.0 * f64::from(w);
        let whole = (num_of(&p, "pitch") == 0.0 && num_of(&p, "roll") == 0.0 && (by - by.round()).abs() < 1e-3).then_some(if undo { -by.round() as i64 } else { by.round() as i64 });
        let turn = turn_of(&p);
        made.push(match (img, whole) {
            (Img::Byte(i), Some(by)) => Img::Byte(pano::shifted(i, by)),
            (Img::Byte(i), None) => Img::Byte(pano::turned(i, turn, undo)),
            (Img::Light(l), Some(by)) => Img::Light(Light { img: pano::shifted(&l.img, by), gain: l.gain }),
            (Img::Light(l), None) => Img::Light(Light { img: pano::turned(&l.img, turn, undo), gain: l.gain }),
        });
        if let Some(m) = &masks {
            let m = matching(cyc(m, k), (w, h))?;
            along.push(whole.map_or_else(|| pano::turned(&m, turn, undo), |by| pano::shifted(&m, by)));
        }
    }
    out(vec![imgs_out(made), if along.is_empty() { None } else { mask_out(along) }])
}

/// Pictures into panoramas: all of them into one, six at a time where they are a cube's, or as many each as there are for each ground.
fn join(nums: &Nums, ins: &[Option<Data>]) -> Result<LocalOut, String> {
    let all = imgs_at(ins, 0).filter(|v| !v.is_empty()).ok_or("少一张图")?;
    let masks = masks_at(ins, 1).filter(|v| !v.is_empty());
    let grounds = imgs_at(ins, 2).filter(|v| !v.is_empty());
    grounds.iter().flatten().try_for_each(|g| pano::checked(g.size()))?;
    let p0 = nums.params(0);
    let cube = choice(&p0, "views", VIEWS) == 1;
    // (one picture with several angles is put there several times)
    let n = if cube { all.len() } else { all.len().max(nums.len()) };
    if cube && !n.is_multiple_of(6) {
        return Err(format!("六面图要 6 张一组（前、左、后、右、上、下），接进来 {n} 张"));
    }
    let count = match &grounds {
        Some(g) if g.len() > 1 || !cube => g.len(),
        _ if cube => n / 6,
        _ => 1,
    };
    if !n.is_multiple_of(count) || cube && n / count % 6 != 0 {
        return Err(format!("底图有 {count} 张，图像有 {n} 张：每张底图要一样多"));
    }
    let per = n / count;
    let (mut made, mut free) = (Vec::new(), Vec::new());
    for g in 0..count {
        let ground = grounds.as_ref().map(|v| cyc(v, g));
        let these = g * per..(g + 1) * per;
        let imgs: Vec<&Img> = these.clone().map(|k| cyc(&all, k)).collect();
        let along = these.clone().map(|k| masks.as_ref().map(|m| matching(cyc(m, k), cyc(&all, k).size())).transpose()).collect::<Result<Vec<_>, _>>()?;
        let cams: Vec<Camera> = these.map(|k| if cube { cameras(&p0)[k % 6] } else { cameras(&nums.params(k))[0] }).collect();
        let (w, h) = match ground {
            Some(g) => g.size(),
            None => sized(num_of(&p0, "width").max(0.0) as u32, imgs.iter().zip(&cams).map(|(i, c)| i.size().0 as f32 / c.reach).fold(0f32, f32::max)),
        };
        // (the sides of a cube fade into nothing: they meet)
        let feather = if cube { 0.0 } else { num_of(&p0, "feather").max(0.0) as f32 };
        let gain = ground.and_then(Img::gain).or_else(|| imgs.iter().find_map(|i| i.gain()));
        let (img, m) = match gain {
            None => {
                let bytes = |i: &Img| if let Img::Byte(b) = i { b.clone() } else { RgbaImage::default() };
                let (imgs, ground): (Vec<RgbaImage>, _) = (imgs.into_iter().map(bytes).collect(), ground.map(bytes));
                let (o, m) = pano::joined(ground.as_ref(), &sights(&imgs, &along, &cams), w, h, feather);
                (Img::Byte(o), m)
            }
            Some(gain) => {
                let (imgs, ground): (Vec<Rgba32FImage>, _) = (imgs.into_iter().map(|i| i.light(gain).img).collect(), ground.map(|g| g.light(gain).img));
                let (img, m) = pano::joined(ground.as_ref(), &sights(&imgs, &along, &cams), w, h, feather);
                (Img::Light(Light { img, gain }), m)
            }
        };
        made.push(img);
        free.push(m);
    }
    out(vec![imgs_out(made), mask_out(free)])
}

fn sights<'a, P>(imgs: &'a [P], masks: &'a [Option<GrayImage>], cams: &[Camera]) -> Vec<Sight<'a, P>> {
    imgs.iter().zip(masks).zip(cams).map(|((img, mask), cam)| Sight { img, mask: mask.as_ref(), cam: *cam }).collect()
}

/// How large a panorama is: as wide as told, or (0) as fine as the finest picture in it (`dense`: its pixels at a distance of 1, half of them).
fn sized(width: u32, dense: f32) -> (u32, u32) {
    let w = if width > 0 { width } else { ((dense / 2.0 * std::f32::consts::TAU / 8.0).round() * 8.0).clamp(64.0, MAX_SIDE as f32) as u32 };
    let h = (w.min(MAX_SIDE) / 2).max(1);
    (h * 2, h)
}

#[cfg(test)]
mod tests {
    use image::{Luma, Rgba};
    use serde_json::json;

    use super::super::super::Px;
    use super::super::lit::tests::{bytes, lights, lit, run};
    use super::*;
    use crate::pano::tests::told;

    fn pano() -> Light {
        Light { img: told(512), gain: 0.7 }
    }

    fn masks(o: &LocalOut, k: usize) -> Vec<GrayImage> {
        masks_at(&o.outs, k).unwrap()
    }

    #[test]
    fn a_cube_and_back() {
        let l = pano();
        let faces = run(Do::PanoView, &[("views", json!("六面图")), ("side", json!(200))], vec![lit(&l)]).unwrap();
        let six = lights(&faces, 0);
        assert!(six.len() == 6 && six.iter().all(|f| f.size() == (200, 200) && f.gain == 0.7) && faces.outs[1].is_none());
        // (front, left, back, right, up, down: which way each looks)
        let way = |l: &Light| { let p = l.img[(100, 100)]; [p[0], p[1], p[2]].map(|v| (v * 2.0 - 1.0).round() as i32) };
        assert_eq!(six.iter().map(way).collect::<Vec<_>>(), [[0, 0, 1], [-1, 0, 0], [0, 0, -1], [1, 0, 0], [0, 1, 0], [0, -1, 0]]);
        let back = run(Do::PanoJoin, &[("views", json!("六面图"))], vec![faces.outs[0].clone()]).unwrap();
        let (o, free) = (&lights(&back, 0)[0], &masks(&back, 1)[0]);
        // (as fine as the sides: 200 pixels over 90°, at their middle)
        assert_eq!(o.size(), (632, 316));
        assert!(free.pixels().all(|p| p[0] == 0) && way(&Light { img: image::imageops::crop_imm(&o.img, 216, 58, 200, 200).to_image(), gain: 1.0 }) == [0, 0, 1]);
        let five = Some(faces.outs[0].as_ref().unwrap().pick(&[0, 1, 2, 3, 4]));
        assert!(run(Do::PanoJoin, &[("views", json!("六面图"))], vec![five]).is_err());
    }

    /// One view taken out, painted over and put back: that part is new, all else is as it was, whatever the numbers' lists are.
    #[test]
    fn a_part_is_painted_over() {
        let ground = RgbaImage::from_fn(400, 200, |x, y| Rgba([(x / 2) as u8, y as u8, 9, 255]));
        let at = [("yaw", json!(-90)), ("pitch", json!(10)), ("fov", json!(60)), ("width", json!(120)), ("height", json!(120))];
        let view = run(Do::PanoView, &at, vec![bytes(&ground)]).unwrap();
        assert!(matches!(&view.outs[0], Some(Data::Image(v)) if v.len() == 1 && (v[0].w, v[0].h) == (120, 120) && v[0].light.is_none()));
        let red = bytes(&RgbaImage::from_pixel(120, 120, Rgba([255, 0, 0, 255])));
        let o = run(Do::PanoJoin, &at[..3], vec![red.clone(), None, bytes(&ground)]).unwrap();
        let Some(Data::Image(v)) = &o.outs[0] else { panic!() };
        let (made, free) = (v[0].to_rgba(), &masks(&o, 1)[0]);
        assert_eq!((made.dimensions(), made[(100, 89)].0, free[(100, 89)][0]), ((400, 200), [255, 0, 0, 255], 0));
        assert!(made.enumerate_pixels().filter(|(x, y, _)| free[(*x, *y)][0] == 255).all(|(x, y, p)| *p == ground[(x, y)]));
        // (one picture at four angles; one angle a picture)
        let yaws = vec![Some(Data::Number(vec![0.0, 90.0, 180.0, 270.0]))];
        let port = super::super::super::def(Do::PanoView).inputs.iter().position(|s| s.widget == Some("yaw")).unwrap();
        let mut ins = vec![bytes(&ground)];
        ins.resize_with(port, || None);
        ins.extend(yaws);
        let four = run(Do::PanoView, &[("width", json!(64)), ("height", json!(64))], ins).unwrap();
        assert!(matches!(&four.outs[0], Some(Data::Image(v)) if v.len() == 4 && v[0].hash != v[1].hash));
        // light put on 8 bits: all of it is light
        let sun = Light { img: Rgba32FImage::from_pixel(120, 120, Rgba([900.0, 0.0, 0.0, 1.0])), gain: 0.5 };
        let o = run(Do::PanoJoin, &at[..3], vec![lit(&sun), None, bytes(&ground)]).unwrap();
        assert!((lights(&o, 0)[0].img[(100, 89)][0] - 900.0).abs() < 0.1);
    }

    /// The demo's workflow, run as soon as its file is chosen: the run waits until that is read, and the sun is in the file it saves.
    #[test]
    fn a_workflow_from_an_exr_to_an_exr() {
        let mut app = crate::graph::tests::demo_app();
        crate::demo::load(&mut app, "graph-panorama").unwrap();
        crate::graph::tests::settle(&mut app);
        assert!(app.graph.done.first().is_some_and(|d| d.ok), "{:?}", app.graph.note);
        let saved: Vec<_> = std::fs::read_dir(app.outputs_dir()).unwrap().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "exr")).collect();
        let l = crate::light::read(&std::fs::read(&saved[0]).unwrap()).unwrap().unwrap();
        assert!(l.size() == (2048, 1024) && l.img.pixels().any(|p| p[0] > 8000.0));
        // (the word is where the view was: 35° to the left)
        let white = l.img.enumerate_pixels().filter(|(_, y, p)| *y > 520 && p.0[..3].iter().all(|v| (*v - 1.0).abs() < 1e-2)).map(|(x, ..)| x as f32 / 2048.0 * 360.0 - 180.0);
        let (sum, n) = white.fold((0.0, 0), |(s, n), x| (s + x, n + 1));
        assert!(n > 500 && (sum / n as f32 + 35.0).abs() < 4.0, "{n} {}", sum / n as f32);
    }

    /// How long an 8K panorama of light takes: `cargo test --profile dev-opt how_long -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn how_long_an_8k_one_takes() {
        let mut at = std::time::Instant::now();
        let mut lap = |what: &str| {
            println!("{what}: {} ms", at.elapsed().as_millis());
            at = std::time::Instant::now();
        };
        let l = Light::exposed(told(8192));
        lap("made up");
        let file = l.exr(false).unwrap();
        lap("EXR written");
        crate::light::read(&file).unwrap().unwrap();
        lap("EXR read");
        l.look(0.0);
        lap("its look");
        let i = lit(&l);
        lap("on a wire");
        let faces = run(Do::PanoView, &[("views", json!("六面图")), ("side", json!(2048))], vec![i.clone()]).unwrap();
        lap("a cube of 2048");
        run(Do::PanoJoin, &[("views", json!("六面图"))], vec![faces.outs[0].clone()]).unwrap();
        lap("back into one");
        run(Do::PanoTurn, &[("yaw", json!(10)), ("pitch", json!(5))], vec![i.clone()]).unwrap();
        lap("turned");
        run(Do::Resize, &[("width", json!(4096)), ("height", json!(2048))], vec![i]).unwrap();
        lap("half as large");
        let around = crate::pano::Around::Light(l);
        lap("-");
        around.draw(30.0, 10.0, 1.0, 0.0, 2400, 1244);
        lap("the viewer's picture, 2400 x 1244");
    }

    #[test]
    fn turned_about_with_its_mask() {
        let l = pano();
        let left = Some(Data::Mask(vec![Px::gray(GrayImage::from_fn(512, 256, |x, _| Luma([if x < 256 { 255 } else { 0 }])))]));
        let o = run(Do::PanoTurn, &[("yaw", json!(180))], vec![lit(&l), left.clone()]).unwrap();
        assert!((masks(&o, 1)[0][(300, 9)][0], masks(&o, 1)[0][(10, 9)][0]) == (255, 0));
        let again = run(Do::PanoTurn, &[("yaw", json!(180)), ("inverse", json!(true))], vec![o.outs[0].clone()]).unwrap();
        assert!(lights(&again, 0)[0].img == l.img, "by whole pixels nothing is lost");
        let by = [("yaw", json!(20)), ("pitch", json!(-35)), ("roll", json!(15))];
        let o = run(Do::PanoTurn, &by, vec![lit(&l), left]).unwrap();
        let again = run(Do::PanoTurn, &[&by[..], &[("inverse", json!(true))]].concat(), vec![o.outs[0].clone()]).unwrap();
        assert!(lights(&again, 0)[0].img.iter().zip(l.img.iter()).all(|(a, b)| (a - b).abs() < 0.02));
        assert!(run(Do::PanoTurn, &[], vec![bytes(&RgbaImage::new(300, 200))]).is_err_and(|e| e.contains("300 × 200")));
    }
}
