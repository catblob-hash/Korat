//! A graph with a node of before, renewed: the same wires lead to the same results.

use ::image::{GrayImage, Luma, Rgba, RgbaImage};

use super::super::super::local::{Dirs, Own, run_node};
use super::*;

fn noise(n: usize, seed: u32) -> Vec<u8> {
    let mut s = seed.wrapping_mul(2654435761) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s >> 9) as u8
        })
        .collect()
}

/// An opaque picture of noise.
fn pic(w: u32, h: u32, seed: u32) -> RgbaImage {
    let v = noise((w * h * 3) as usize, seed);
    RgbaImage::from_fn(w, h, |x, y| {
        let i = ((y * w + x) * 3) as usize;
        Rgba([v[i], v[i + 1], v[i + 2], 255])
    })
}

/// An opaque picture without hard edges.
fn soft(w: u32, h: u32) -> RgbaImage {
    RgbaImage::from_fn(w, h, |x, y| Rgba([(x * 255 / w) as u8, (y * 255 / h) as u8, 255 - (x * 255 / w) as u8, 255]))
}

fn mask(w: u32, h: u32, f: impl Fn(u32, u32) -> u8) -> GrayImage {
    GrayImage::from_fn(w, h, |x, y| Luma([f(x, y)]))
}

fn images(v: &[RgbaImage]) -> Data {
    Data::Image(v.iter().cloned().map(Px::rgba).collect())
}

fn masks(v: &[GrayImage]) -> Data {
    Data::Mask(v.iter().cloned().map(Px::gray).collect())
}

/// What an output carries, everything before it run. `given`: what the nodes give that stand for what is wired in.
fn made(g: &Graph, (id, out): (u64, usize), given: &HashMap<u64, Data>) -> Data {
    if let Some(d) = given.get(&id) {
        return d.clone();
    }
    let n = g.node(id).unwrap();
    let ins: Vec<Option<Data>> = def(n.op)
        .inputs
        .iter()
        .enumerate()
        .map(|(p, s)| {
            let d = made(g, g.input_of(id, p)?, given);
            let ty = s.as_which(d.ty());
            Some(d.convert(ty).unwrap())
        })
        .collect();
    let none = || std::path::PathBuf::from("/nowhere");
    let made = run_node(def(n.op), &n.params, &ins, Own::default(), &Dirs { outputs: none(), temp: none(), inputs: none(), origin: None }).unwrap_or_else(|e| panic!("{:?}: {e}", n.op));
    made.outs[out].clone().unwrap_or_else(|| panic!("{:?} gives nothing out of {out}", n.op))
}

/// How far two results are apart: the most of a value, and the mean. They have to be of one kind, number and size.
fn apart(a: &Data, b: &Data) -> (u8, f64) {
    match (a, b) {
        (Data::Image(x), Data::Image(y)) | (Data::Mask(x), Data::Mask(y)) => {
            assert_eq!(x.iter().map(|p| (p.w, p.h)).collect::<Vec<_>>(), y.iter().map(|p| (p.w, p.h)).collect::<Vec<_>>(), "sizes");
            let off = || x.iter().zip(y).flat_map(|(x, y)| x.px.iter().zip(y.px.iter())).map(|(a, b)| a.abs_diff(*b));
            (off().max().unwrap(), off().map(f64::from).sum::<f64>() / off().count() as f64)
        }
        (Data::Number(x), Data::Number(y)) => {
            assert_eq!(x, y);
            (0, 0.0)
        }
        _ => panic!("{:?} and {:?}", a.ty(), b.ty()),
    }
}

/// A node of before with things wired into it and something behind each of its outputs, renewed. `most`: how far a result may be from what
/// it gave (the most, the mean). Then the same with its numbers wired in.
fn same(op: Op, p: &[(&str, Value)], ins: &[(&str, Data)], most: (u8, f64)) -> Graph {
    let mut last = None;
    for by_wire in [false, true] {
        let mut g = Graph::default();
        let id = g.add(op, 1000.0, 500.0);
        set(&mut g, id, p);
        let mut given = HashMap::new();
        let put = |g: &mut Graph, input: &str, d: Data, given: &mut HashMap<u64, Data>| {
            let from = g.add(match d { Data::Image(_) => Op::SolidImage, Data::Mask(_) => Op::SolidMask, _ => Op::Seed }, 0.0, 0.0);
            wire(g, (from, 0), id, input);
            given.insert(from, d);
        };
        for (input, d) in ins {
            put(&mut g, input, d.clone(), &mut given);
        }
        if by_wire {
            for (key, v) in p {
                if let Some(v) = v.as_f64() {
                    put(&mut g, key, Data::Number(vec![v]), &mut given);
                }
            }
        }
        // (what it gave)
        let n = g.node(id).unwrap();
        let old = was::run(op, &n.params, &(0..def(op).inputs.len()).map(|p| g.input_of(id, p).map(|f| given[&f.0].clone())).collect::<Vec<_>>());
        let behind: Vec<u64> = def(op)
            .outputs
            .iter()
            .enumerate()
            .map(|(o, s)| {
                let (to, input) = match s.ty {
                    Ty::Number => (Op::Math, "a"),
                    Ty::Mask => (Op::MaskAdjust, "遮罩"),
                    _ => (Op::SplitAlpha, "图像"),
                };
                let n = g.add(to, 2000.0, 0.0);
                wire(&mut g, (id, o), n, input);
                n
            })
            .collect();
        let around: Vec<u64> = g.nodes.iter().map(|n| n.id).filter(|n| *n != id).collect();
        super::super::renew(&mut g);
        // (nothing it put in lies over anything else it put in)
        let put: Vec<&Node> = g.nodes.iter().filter(|n| !around.contains(&n.id)).collect();
        for (k, a) in put.iter().enumerate() {
            for b in put[..k].iter().filter(|b| b.pack == a.pack) {
                assert!(!g.item_rect(a.id).unwrap().intersects(&g.item_rect(b.id).unwrap()), "{op:?}: {:?} over {:?}", a.op, b.op);
            }
        }
        assert!(g.nodes.iter().all(|n| !def(n.op).title.is_empty() || n.op == Op::Math), "{op:?}: a node of before is left");
        for (o, n) in behind.iter().enumerate() {
            let from = g.input_of(*n, if def(op).outputs[o].ty == Ty::Number { input_at(Op::Math, "a").unwrap() } else { 0 }).unwrap_or_else(|| panic!("{op:?}: the wire out of {o} is gone"));
            let got = made(&g, from, &given);
            let off = apart(old[o].as_ref().unwrap(), &got);
            assert!(off.0 <= most.0 && off.1 <= most.1, "{op:?} {p:?} out {o}{}: {off:?}", if by_wire { ", by wire" } else { "" });
        }
        // (what is of now stays as it is)
        let state = |g: &Graph| (g.nodes.iter().map(|n| (n.id, n.op, n.params.clone())).collect::<Vec<_>>(), g.wires.clone(), g.packs.clone());
        let before = state(&g);
        super::super::renew(&mut g);
        assert_eq!(state(&g), before, "{op:?}: renewed twice");
        last.get_or_insert(g);
    }
    last.unwrap()
}

const EXACT: (u8, f64) = (0, 0.0);

#[test]
fn sizes() {
    let i = || ("图像", images(&[pic(37, 23, 1), pic(20, 31, 2)]));
    let m = || ("遮罩", masks(&[mask(37, 23, |x, y| (x * y % 256) as u8), mask(9, 9, |x, _| if x > 4 { 255 } else { 0 })]));
    for method in ["nearest-exact", "bilinear", "area", "bicubic", "lanczos"] {
        for (w, h, crop) in [(16, 16, true), (16, 16, false), (50, 0, true), (0, 40, false), (0, 0, false)] {
            let g = same(Op::Scale, &[("width", json!(w)), ("height", json!(h)), ("crop", json!(crop)), ("method", json!(method))], &[i(), m()], EXACT);
            assert_eq!(g.nodes.iter().filter(|n| n.op == Op::Resize).count(), 1);
        }
        same(Op::ScaleBy, &[("scale_by", json!(0.35)), ("method", json!(method))], &[i(), m()], EXACT);
        same(Op::ScalePixels, &[("megapixels", json!(0.01)), ("method", json!(method))], &[i()], EXACT);
        same(Op::ScaleSide, &[("side", json!(64)), ("method", json!(method))], &[i(), m()], EXACT);
        for color in ["白", "黑"] {
            same(Op::ResizePad, &[("target_width", json!(40)), ("target_height", json!(33)), ("padding_color", json!(color)), ("interpolation", json!(method))], &[i()], EXACT);
        }
    }
}

#[test]
fn crops() {
    let i = || ("图像", images(&[pic(37, 23, 1), pic(20, 31, 2)]));
    let m = || ("遮罩", masks(&[mask(37, 23, |x, y| (x * y % 256) as u8), mask(9, 9, |x, _| if x > 4 { 255 } else { 0 })]));
    for (x, y, w, h) in [(3, 5, 8, 9), (30, 20, 100, 100), (90, 90, 5, 5), (0, 0, 1, 1)] {
        let p = [("x", json!(x)), ("y", json!(y)), ("width", json!(w)), ("height", json!(h))];
        same(Op::Crop, &p, &[i(), m()], EXACT);
        same(Op::Crop, &p, &[i()], EXACT);
        same(Op::CropMask, &p, &[m()], EXACT);
    }
    for (w, h) in [(10, 11), (512, 7), (512, 512)] {
        same(Op::CenterCrop, &[("width", json!(w)), ("height", json!(h))], &[i()], EXACT);
        let g = same(Op::RandomCrop, &[("width", json!(w)), ("height", json!(h)), ("seed", json!(77.0)), (SEED_CONTROL, json!(SEED_RANDOM))], &[i()], EXACT);
        assert!(g.nodes.iter().any(|n| n.op == Op::ImageCrop && n.seed_random()), "the dice stay lit");
    }
    let spots = [mask(40, 30, |x, y| if (7..19).contains(&x) && (11..13).contains(&y) { 40 } else { 0 }), mask(10, 6, |_, _| 0)];
    for pad in [0, 3, 50] {
        let g = same(Op::MaskBounds, &[("padding", json!(pad))], &[("遮罩", masks(&spots))], EXACT);
        assert_eq!(g.nodes.iter().filter(|n| matches!(n.op, Op::ImageCrop | Op::ImageSize)).count(), 2);
    }
}

#[test]
fn turns() {
    for turn in ["不转", "顺时针 90°", "180°", "逆时针 90°"] {
        for flip in ["不翻", "左右", "上下"] {
            same(Op::Rotate, &[("rotate", json!(turn)), ("flip", json!(flip))], &[("图像", images(&[pic(7, 4, 1), pic(5, 9, 2)])), ("遮罩", masks(&[mask(7, 4, |x, y| (x * 30 + y) as u8)]))], EXACT);
        }
    }
}

#[test]
fn borders() {
    let i = || ("图像", images(&[pic(37, 23, 1), pic(60, 41, 2)]));
    for feather in [0, 4, 9] {
        let p = [("left", json!(3)), ("top", json!(0)), ("right", json!(5)), ("bottom", json!(2)), ("feathering", json!(feather))];
        same(Op::Pad, &p, &[i()], EXACT);
        same(Op::Pad, &p, &[i(), ("遮罩", masks(&[mask(37, 23, |x, _| (x * 6) as u8)]))], EXACT);
    }
    for style in ["颜色", "镜像"] {
        for way in [("按像素", "left", json!(9)), ("按倍数放大", "multiplier", json!(1.37)), ("补到倍数", "multiple", json!(32))] {
            for color in ["#0080ff", "nonsense"] {
                same(Op::PadImage, &[("padding_type", json!(way.0)), (way.1, way.2.clone()), ("bottom", json!(60)), ("padding_style", json!(style)), ("color", json!(color))], &[i()], EXACT);
            }
        }
    }
    // (feathered: ComfyUI's two nodes let it fall by slightly different squares)
    let wide = ("图像", images(&[soft(120, 90)]));
    let g = same(Op::PadImage, &[("left", json!(20)), ("top", json!(10)), ("color", json!("#ff0000")), ("feathering", json!(16))], &[wide], (30, 1.1));
    assert!(g.nodes.iter().any(|n| n.op == Op::Layer));
}

#[test]
fn colours_and_filters() {
    let i = || ("图像", images(&[pic(41, 29, 3)]));
    let colour = [("brightness", json!(0.1)), ("contrast", json!(1.3)), ("saturation", json!(0.4)), ("invert", json!(true))];
    same(Op::Adjust, &colour, &[i()], EXACT);
    let g = same(Op::Adjust, &[], &[i()], EXACT);
    assert_eq!(g.nodes.iter().filter(|n| n.op == Op::AdjustColor).count(), 1);
    // (its blur was a gaussian of so many pixels already)
    for blur in [0.5, 3.0, 11.5] {
        let g = same(Op::Adjust, &[("blur", json!(blur))], &[i()], EXACT);
        assert!(g.nodes.iter().any(|n| n.op == Op::GaussBlur && n.num("radius") == Some(blur)));
        same(Op::Adjust, &[&colour[..], &[("blur", json!(blur))]].concat(), &[i()], EXACT);
    }
    same(Op::Adjust, &[&colour[..2], &[("blur", json!(1.0)), ("sharpen", json!(0.8))]].concat(), &[i()], (12, 1.5));
    same(Op::ImgInvert, &[], &[i()], EXACT);
    same(Op::ImgInvert, &[], &[("图像", images(&[RgbaImage::from_fn(9, 3, |x, y| Rgba([x as u8, 9, 200, (y * 100) as u8]))]))], EXACT);
}

/// ComfyUI's radius and sigma as the one radius a blur has: of all there are, the one that spreads as far.
#[test]
fn the_radius_of_a_blur() {
    // (three taps of 0.27, 0.45, 0.27)
    assert!((spread(1.0, 1) - 0.7403).abs() < 1e-3);
    for (r, sigma) in [(1.0, 1.0), (4.0, 0.4), (10.0, 1.0), (31.0, 10.0)] {
        let now = radius_of(r, sigma);
        let (then, is) = (spread(sigma * r, r as i64), spread(now, (now * 2.5).ceil() as i64));
        assert!((then - is).abs() < 0.07 * then, "{r} {sigma}: {now} spreads {is}, not {then}");
    }
    let edges = || ("图像", images(&[RgbaImage::from_fn(80, 60, |x, y| if (x / 16 + y / 16) % 2 == 0 { Rgba([250, 240, 40, 255]) } else { Rgba([20, 60, 90, 255]) })]));
    for (r, sigma) in [(1, 1.0), (3, 0.4), (10, 0.5), (20, 0.3)] {
        same(Op::ImgBlur, &[("blur_radius", json!(r)), ("sigma", json!(sigma))], &[edges()], (32, 2.8));
        same(Op::ImgSharpen, &[("sharpen_radius", json!(r)), ("sigma", json!(sigma)), ("alpha", json!(0.05))], &[edges()], (32, 2.8));
    }
    // (a strength of 0 is none)
    same(Op::ImgSharpen, &[("alpha", json!(0.0))], &[edges()], EXACT);
}

#[test]
fn layers() {
    let base = || ("底图", images(&[pic(40, 30, 1), pic(33, 21, 2)]));
    for top in [pic(40, 30, 5), pic(17, 40, 6)] {
        let top = || ("上层", images(&[top.clone()]));
        for mode in ["normal", "multiply", "screen", "overlay", "soft_light", "difference"] {
            for factor in [0.0, 0.5, 0.37, 1.0] {
                same(Op::Blend, &[("blend_mode", json!(mode)), ("factor", json!(factor))], &[base(), top()], EXACT);
            }
            // (through a mask it was rounded twice)
            let one = ("底图", images(&[pic(40, 30, 1)]));
            same(Op::Blend, &[("blend_mode", json!(mode)), ("factor", json!(0.6))], &[one, top(), ("遮罩", masks(&[mask(40, 30, |x, y| (x * 6 + y) as u8)]))], (1, 0.5));
        }
        for (x, y) in [(0, 0), (-5, 7), (30, 25), (500, -500)] {
            for resize in [false, true] {
                let p = [("x", json!(x)), ("y", json!(y)), ("resize_source", json!(resize))];
                same(Op::Composite, &p, &[base(), top()], EXACT);
                same(Op::Composite, &p, &[base(), top(), ("遮罩", masks(&[mask(12, 40, |x, y| (x * 20 + y) as u8)]))], EXACT);
            }
        }
    }
}

#[test]
fn porter_duff() {
    let (hard_s, hard_d) = (mask(24, 18, |x, _| if x < 9 { 255 } else { 0 }), mask(24, 18, |_, y| if y < 7 { 255 } else { 0 }));
    let (soft_s, soft_d) = (mask(24, 18, |x, _| (x * 10) as u8), mask(24, 18, |_, y| (y * 14) as u8));
    for mode in ["ADD", "CLEAR", "DARKEN", "DST", "DST_ATOP", "DST_IN", "DST_OUT", "DST_OVER", "LIGHTEN", "MULTIPLY", "OVERLAY", "SCREEN", "SRC", "SRC_ATOP", "SRC_IN", "SRC_OUT", "SRC_OVER", "XOR"] {
        for (k, (s, d)) in [(&hard_s, &hard_d), (&soft_s, &soft_d)].into_iter().enumerate() {
            // (where both are half there, Linear Dodge covers as any mode does, and ADD added that up too)
            let most = if mode == "ADD" && k == 1 { continue } else { (1, 0.5) };
            let ins = [("源", images(&[pic(24, 18, 8)])), ("源遮罩", masks(&[s.clone()])), ("目标", images(&[pic(24, 18, 9)])), ("目标遮罩", masks(&[d.clone()]))];
            let g = same(Op::PorterDuff, &[("mode", json!(mode))], &ins, most);
            assert_eq!((g.packs.len(), g.packs[0].name().as_str(), g.packs[0].outs.len()), (1, "Porter-Duff 合成", 2), "{mode}");
        }
    }
}

#[test]
fn put_beside_each_other() {
    let (a, b) = (|| ("图像", images(&[pic(40, 30, 1), pic(21, 33, 4)])), || ("图像2", images(&[pic(18, 25, 2)])));
    for side in ["右", "下", "左", "上"] {
        for matched in [true, false] {
            for gap in [0, 7] {
                same(Op::Stitch, &[("side", json!(side)), ("match", json!(matched)), ("spacing", json!(gap))], &[a(), b()], EXACT);
            }
        }
    }
    let five: Vec<RgbaImage> = (1..6).map(|k| pic(20 + k, 30 - k, k)).collect();
    for cols in [1, 3, 8] {
        same(Op::ImageGrid, &[("columns", json!(cols)), ("cell_width", json!(32)), ("cell_height", json!(24)), ("padding", json!(3))], &[("图像", images(&five))], EXACT);
    }
}

#[test]
fn channels_and_masks() {
    let clear = RgbaImage::from_fn(12, 8, |x, y| Rgba([(x * 20) as u8, (y * 30) as u8, 90, (x * y * 3) as u8]));
    let i = || ("图像", images(&[pic(12, 8, 1), clear.clone()]));
    same(Op::SplitChannels, &[], &[i()], EXACT);
    same(Op::RgbToYuv, &[], &[i()], EXACT);
    same(Op::YuvToRgb, &[], &[("Y", images(&[pic(12, 8, 1)])), ("U", images(&[pic(12, 8, 2)])), ("V", images(&[pic(12, 8, 3)]))], EXACT);
    for channel in ["亮度", "红", "绿", "蓝", "透明度"] {
        same(Op::ImageToMask, &[("channel", json!(channel))], &[i()], EXACT);
    }
    same(Op::ColorToMask, &[("color", json!("#28003c"))], &[("图像", images(&[RgbaImage::from_fn(6, 6, |x, _| Rgba([40 + x as u8, 0, 60, 255]))]))], EXACT);
}

/// Crop to Mask: what it did in one node takes several, in a pack called as it was. (Its box was a pixel or two wider than what the mask
/// covers, so an edge may be off by as much.)
#[test]
fn a_crop_to_a_mask() {
    let round = |cx: f32, cy: f32, r: f32| mask(160, 120, move |x, y| ((r + 0.5 - (x as f32 - cx).hypot(y as f32 - cy)).clamp(0.0, 1.0) * 255.0) as u8);
    let i = || ("图像", images(&[soft(160, 120)]));
    let sized = |w: i32, h: i32| [("width", json!(w)), ("height", json!(h)), ("background", json!("#204060"))];
    for (w, h) in [(128, 128), (128, 64), (64, 160)] {
        for (cx, cy) in [(80.0, 60.0), (30.0, 100.0)] {
            let g = same(Op::CropToMask, &sized(w, h), &[i(), ("遮罩", masks(&[round(cx, cy, 25.0)]))], (255, 4.0));
            let pack = &g.packs[0];
            assert_eq!((g.packs.len(), pack.name().as_str(), pack.ins.len(), pack.outs.len()), (1, "按遮罩裁剪", 2, 1));
        }
        same(Op::CropToMask, &[&sized(w, h)[..], &[("pad_factor", json!(1.4))]].concat(), &[i(), ("遮罩", masks(&[round(80.0, 60.0, 25.0)]))], (255, 4.0));
    }
    // (grown: by a square of its own, whatever is wired in)
    let mut g = Graph::default();
    let id = g.add(Op::CropToMask, 0.0, 0.0);
    set(&mut g, id, &[("grow_mask", json!(-6))]);
    renew(&mut g);
    assert!(g.nodes.iter().any(|n| n.op == Op::Morphology && n.text("operation") == "腐蚀" && n.num("kernel_size") == Some(13.0)));
}

/// Mask to Image: gone where a picture is wanted, for a mask is one there; where a mask would stay one, a node hands on the picture.
#[test]
fn a_mask_as_a_picture() {
    let g = &mut Graph::default();
    let (from, id, to) = (g.add(Op::SolidMask, 0.0, 0.0), g.add(Op::MaskToImage, 300.0, 0.0), g.add(Op::SplitAlpha, 600.0, 0.0));
    wire(g, (from, 0), id, "遮罩");
    wire(g, (id, 0), to, "图像");
    renew(g);
    assert_eq!((g.nodes.len(), g.input_of(to, 0)), (2, Some((from, 0))));
    for (op, input) in [(Op::Resize, "图像"), (Op::Preview, "输入"), (Op::Morphology, "图像")] {
        let g = &mut Graph::default();
        let (from, id, to) = (g.add(Op::SolidMask, 0.0, 0.0), g.add(Op::MaskToImage, 300.0, 0.0), g.add(op, 600.0, 0.0));
        wire(g, (from, 0), id, "遮罩");
        wire(g, (id, 0), to, input);
        renew(g);
        assert_eq!((g.node(id).map(|n| n.op), g.input_of(to, 0), g.out_ty((id, 0))), (Some(Op::AdjustColor), Some((id, 0)), Some(Ty::Image)), "{op:?}");
        let given = HashMap::from([(from, masks(&[mask(3, 2, |x, y| (x * 50 + y) as u8)]))]);
        assert_eq!(apart(&made(g, (id, 0), &given), &images(&[RgbaImage::from_fn(3, 2, |x, y| { let v = (x * 50 + y) as u8; Rgba([v, v, v, 255]) })])).0, 0);
    }
}

/// A video's crop is the one crop, and what is wired behind it still takes a video.
#[test]
fn a_crop_of_a_video() {
    let g = &mut Graph::default();
    let (film, id, end, n) = (g.add(Op::LoadVideo, 0.0, 0.0), g.add(Op::CropVideo, 300.0, 0.0), g.add(Op::ConcatVideo, 600.0, 0.0), g.add(Op::Seed, 0.0, 300.0));
    set(g, id, &[("x", json!(4)), ("height", json!(120))]);
    wire(g, (film, 0), id, "视频");
    wire(g, (n, 0), id, "width");
    g.connect(id, 0, end, 0).unwrap();
    renew(g);
    let now = g.node(id).unwrap();
    assert_eq!((now.op, now.text("mode").as_str(), now.num("x"), now.num("width"), now.num("height")), (Op::ImageCrop, "坐标", Some(4.0), Some(0.0), Some(120.0)));
    assert_eq!((source(g, id, "图像"), source(g, id, "width"), g.input_of(end, 0), g.out_ty((id, 0))), (Some((film, 0)), Some((n, 0)), Some((id, 0)), Some(Ty::Video)));
}

/// A node in a pack: its slots the pack let out are let out still, whichever node they are of now.
#[test]
fn in_a_pack() {
    for op in [Op::Scale, Op::Adjust, Op::MaskBounds, Op::PadImage, Op::CropToMask, Op::PorterDuff, Op::Stitch, Op::ImageGrid, Op::MaskToImage, Op::Composite] {
        let g = &mut Graph::default();
        let id = g.add(op, 100.0, 100.0);
        if let Some(n) = g.node_mut(id) {
            n.pack = 50;
        }
        set(g, id, &[("blur", json!(2.0)), ("invert", json!(true)), ("feathering", json!(8)), ("resize_source", json!(true)), ("side", json!("左"))].into_iter().filter(|(k, _)| def(op).widgets.iter().any(|w| w.key() == *k)).collect::<Vec<_>>());
        let d = def(op);
        let ins: Vec<(u64, usize)> = d.inputs.iter().enumerate().filter(|(_, s)| !s.socket).map(|(p, _)| (id, p)).collect();
        let outs: Vec<(u64, usize)> = (0..d.outputs.len()).map(|o| (id, o)).collect();
        for (_, p) in &ins {
            let from = g.add(if d.inputs[*p].ty == Ty::Mask { Op::SolidMask } else { Op::SolidImage }, 0.0, 0.0);
            g.connect(from, 0, id, *p).unwrap();
        }
        let (many_in, many_out) = (ins.len(), outs.len());
        g.packs.push(Pack { id: 50, ins, outs, ..Pack::default() });
        super::super::renew(g);
        g.prune();
        let p = g.pack(50).unwrap();
        assert_eq!((p.ins.len(), p.outs.len()), (many_in, many_out), "{op:?}: {p:?}");
        assert!(p.ins.iter().all(|s| g.input_of(s.0, s.1).is_some()), "{op:?}: what was wired in is");
    }
}

/// A wire behind a node whose output is of the kind of what comes in is there again however late in the file its input's wire is.
#[test]
fn a_file_s_wires_in_any_order() {
    let mut app = super::super::super::tests::demo_app();
    let g = &mut app.graph;
    let (one, other, sized, cut, parts) = (g.add(Op::LoadVideo, 0.0, 0.0), g.add(Op::LoadVideo, 0.0, 300.0), g.add(Op::Resize, 300.0, 0.0), g.add(Op::ImageCrop, 600.0, 0.0), g.add(Op::VideoParts, 900.0, 0.0));
    for (from, to) in [(one, sized), (sized, cut), (cut, parts), (other, sized)] {
        g.connect(from, 0, to, 0).unwrap();
    }
    assert_eq!(g.wires.last().map(|w| w.from), Some(other), "the first wire is the last now");
    let clip = copy_items(&app, &[one, other, sized, cut, parts]).unwrap();
    assert!(paste_items(&mut app, &clip, Some((0.0, 2000.0)), false));
    assert_eq!(app.graph.wires.len(), 6);
    let bytes = workflow_bytes(&app).unwrap().0;
    app.demo = false;
    let inst = crate::instances::add(&mut app, "box".into(), crate::conn::ConnSettings::default());
    let path = super::super::super::file::tab_path(&app.data_dir, inst, 5);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, bytes).unwrap();
    assert_eq!(load_tab(&mut app, inst, 5).wires.len(), 6);
    let _ = std::fs::remove_dir_all(&app.data_dir);
}

/// An input that is called something else now is found by what files call it.
#[test]
fn inputs_by_what_they_were_called() {
    for (op, then, now) in INPUTS {
        assert!(super::super::input_now(*op, then) == *now && input_at(*op, now).is_some() && input_at(*op, then).is_none(), "{op:?} {then}");
    }
    assert_eq!(super::super::input_now(Op::MaskCombine, "遮罩2"), "遮罩2");
}
