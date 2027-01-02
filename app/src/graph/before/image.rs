use super::super::local::parse_color;
use super::*;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod was;

pub(super) const RENAMED: &[Renamed] = &[
    (Op::ColorTransfer, "method", &[("Reinhard（Lab）", "Reinhard"), ("MKL（Lab）", "MKL"), ("直方图", "直方图匹配")]),
    (Op::ColorTransfer, "source_stats", &[("逐帧", "逐张"), ("整体", "整批"), ("按某一帧", "指定一张")]),
    (Op::Morphology, "operation", &[("梯度", "形态学梯度")]),
    (Op::ColorSpace, "source", SPACES),
    (Op::ColorSpace, "destination", SPACES),
    (Op::TextOverlay, "align", &[("中", "居中")]),
];

const SPACES: &[(&str, &str)] = &[("HDR", "Rec.2020 HLG"), ("HDR PQ", "Rec.2020 PQ"), ("HDR ACEScct", "ACEScct"), ("HDR LogC3", "LogC3"), ("linear", "线性 sRGB"), ("linear ACEScg", "ACEScg")];

/// Inputs that are called something else now: the node, what a file tells one by, its name now.
pub(super) const INPUTS: &[(Op, &str, &str)] = &[(Op::ColorTransfer, "参考", "参考图像"), (Op::MaskCombine, "遮罩", "遮罩1")];

pub(super) fn defs(v: &mut Vec<Def>) {
    use Ty::{Image as I, Mask as M, Number as N, Video as V};
    let int = |key, def| W::Int { key, label: "", min: f64::MIN, max: f64::MAX, step: 1.0, def };
    let float = |key, def| W::Float { key, label: "", min: f64::MIN, max: f64::MAX, step: 0.01, def };
    let choice = |key, def| W::Combo { key, label: "", src: Src::Fixed(&[]), def };
    let flag = |key, def| W::Toggle { key, label: "", def };
    let color = |key| W::Color { key, label: "", def: "#000000" };
    let i = || vec![slot_of("图像", I)];
    let m = || vec![slot_of("遮罩", M)];
    // (a picture and the mask that went along)
    let with = || (vec![slot_of("图像", I), opt("遮罩", M)], vec![slot_of("图像", I), slot_of("遮罩", M)]);
    for (op, key, widgets) in [
        (Op::Scale, "scale", vec![choice("method", "lanczos"), int("width", 1024.0), int("height", 1024.0), flag("crop", false)]),
        (Op::ScaleBy, "scale-by", vec![choice("method", "lanczos"), float("scale_by", 0.5)]),
        (Op::ScalePixels, "scale-pixels", vec![choice("method", "lanczos"), float("megapixels", 1.0)]),
        (Op::ScaleSide, "scale-side", vec![choice("method", "lanczos"), int("side", 1024.0)]),
        (Op::Crop, "crop", vec![int("width", 512.0), int("height", 512.0), int("x", 0.0), int("y", 0.0)]),
        (Op::Pad, "pad", vec![int("left", 0.0), int("top", 0.0), int("right", 256.0), int("bottom", 0.0), int("feathering", 40.0)]),
        (Op::Rotate, "rotate", vec![choice("rotate", "不转"), choice("flip", "不翻")]),
    ] {
        let (ins, outs) = with();
        v.push(was(op, key, ins, outs, widgets));
    }
    for (op, key, widgets) in [
        (Op::Adjust, "adjust", vec![float("blur", 0.0), float("sharpen", 0.0), float("brightness", 0.0), float("contrast", 1.0), float("saturation", 1.0), flag("invert", false)]),
        (Op::ImgInvert, "invert-image", vec![]),
        (Op::ImgBlur, "blur", vec![int("blur_radius", 1.0), float("sigma", 1.0)]),
        (Op::ImgSharpen, "sharpen", vec![int("sharpen_radius", 1.0), float("sigma", 1.0), float("alpha", 1.0)]),
        (Op::ResizePad, "resize-pad", vec![int("target_width", 512.0), int("target_height", 512.0), choice("padding_color", "白"), choice("interpolation", "area")]),
        (
            Op::PadImage,
            "pad-image",
            vec![
                choice("padding_type", "按像素"),
                int("left", 0.0),
                int("top", 0.0),
                int("right", 0.0),
                int("bottom", 0.0),
                float("multiplier", 1.0),
                int("multiple", 32.0),
                choice("padding_style", "颜色"),
                color("color"),
                int("feathering", 0.0),
            ],
        ),
        (Op::CenterCrop, "center-crop", vec![int("width", 512.0), int("height", 512.0)]),
        (Op::RandomCrop, "random-crop", vec![int("width", 512.0), int("height", 512.0), W::Int { key: "seed", label: "", min: 0.0, max: SEED_MAX, step: 1.0, def: 0.0 }]),
        (Op::ImageGrid, "image-grid", vec![int("columns", 4.0), int("cell_width", 256.0), int("cell_height", 256.0), int("padding", 4.0)]),
    ] {
        v.push(was(op, key, i(), i(), widgets));
    }
    v.push(was(Op::Blend, "blend", vec![slot_of("底图", I), slot_of("上层", I), opt("遮罩", M)], i(), vec![choice("blend_mode", "normal"), float("factor", 0.5)]));
    v.push(was(Op::Composite, "composite", vec![slot_of("底图", I), slot_of("上层", I), opt("遮罩", M)], i(), vec![int("x", 0.0), int("y", 0.0), flag("resize_source", false)]));
    v.push(was(Op::PorterDuff, "porter-duff", vec![slot_of("源", I), slot_of("源遮罩", M), slot_of("目标", I), slot_of("目标遮罩", M)], vec![slot_of("图像", I), slot_of("遮罩", M)], vec![choice("mode", "DST")]));
    v.push(was(Op::Stitch, "stitch", vec![slot_of("图像", I), slot_of("图像2", I)], i(), vec![choice("side", "右"), flag("match", true), int("spacing", 0.0)]));
    v.push(was(Op::CropToMask, "crop-to-mask", vec![slot_of("图像", I), slot_of("遮罩", M)], i(), vec![int("width", 1024.0), int("height", 1024.0), float("pad_factor", 1.0), int("grow_mask", 0.0), color("background")]));
    v.push(was(Op::SplitChannels, "split-channels", i(), vec![slot_of("红", I), slot_of("绿", I), slot_of("蓝", I), slot_of("透明度", M)], vec![]));
    let yuv = || vec![slot_of("Y", I), slot_of("U", I), slot_of("V", I)];
    v.push(was(Op::RgbToYuv, "rgb-to-yuv", i(), yuv(), vec![]));
    v.push(was(Op::YuvToRgb, "yuv-to-rgb", yuv(), i(), vec![]));
    v.push(was(Op::ImageToMask, "image-to-mask", i(), m(), vec![choice("channel", "亮度")]));
    v.push(was(Op::ColorToMask, "color-to-mask", i(), m(), vec![color("color")]));
    v.push(was(Op::MaskToImage, "mask-to-image", m(), i(), vec![]));
    v.push(was(Op::MaskBounds, "mask-bounds", m(), vec![slot_of("X", N), slot_of("Y", N), slot_of("宽度", N), slot_of("高度", N)], vec![int("padding", 0.0)]));
    let place = || vec![int("x", 0.0), int("y", 0.0)];
    v.push(was(Op::CropMask, "crop-mask", m(), m(), place().into_iter().chain([int("width", 512.0), int("height", 512.0)]).collect()));
    v.push(was(Op::CropVideo, "crop-video", vec![slot_of("视频", V)], vec![slot_of("视频", V)], place().into_iter().chain([int("width", 0.0), int("height", 0.0)]).collect()));
}

/// Where what goes into an input goes instead: into another node's; a pack that let the one out lets the other out.
fn hand_in(g: &mut Graph, (id, input): (u64, &str), (to, now): (u64, &str)) {
    let at = |g: &Graph, id: u64, input: &str| g.node(id).and_then(|n| input_at(n.op, input));
    let (Some(p), Some(q)) = (at(g, id, input), at(g, to, now)) else { return };
    if let Some((f, o)) = g.input_of(id, p) {
        g.disconnect(id, p);
        let _ = g.connect(f, o, to, q);
    }
    for pack in &mut g.packs {
        pack.ins.iter_mut().filter(|s| **s == (id, p)).for_each(|s| *s = (to, q));
    }
}

/// Where what came out of an output comes from instead.
fn hand_out(g: &mut Graph, old: (u64, usize), new: (u64, usize)) {
    for (n, p) in goes_to(g, old.0, old.1) {
        let _ = g.connect(new.0, new.1, n, p);
    }
    for pack in &mut g.packs {
        pack.outs.iter_mut().filter(|s| **s == old).for_each(|s| *s = new);
    }
}

/// Puts nodes that do together what one did into a pack in its place, called what it was called: each with where it is in there, in
/// columns and rows. The pack lets out what is wired to something outside, or still has to be.
fn packed(g: &mut Graph, id: u64, title: &str, nodes: &[(u64, (f32, f32))]) {
    let Some(n) = g.node(id) else { return };
    let ((x, y), parent, own) = ((n.x, n.y), n.pack, n.title.clone());
    let pack = g.fresh_id();
    let inside = |id: u64| nodes.iter().any(|n| n.0 == id);
    let (mut ins, mut outs) = (Vec::new(), Vec::new());
    for (id, _) in nodes {
        let Some(n) = g.node(*id) else { continue };
        let let_out = |out: bool, slot: (u64, usize)| g.packs.iter().any(|p| if out { &p.outs } else { &p.ins }.contains(&slot));
        ins.extend(def(n.op).inputs.iter().enumerate().map(|(p, s)| (s, (*id, p))).filter(|(s, at)| g.input_of(at.0, at.1).map_or(!s.optional, |f| !inside(f.0)) || let_out(false, *at)).map(|s| s.1));
        outs.extend((0..def(n.op).outputs.len()).map(|o| (*id, o)).filter(|at| goes_to(g, at.0, at.1).iter().any(|t| !inside(t.0)) || let_out(true, *at)));
    }
    if outs.is_empty() {
        outs.push((id, 0));
    }
    for (id, (col, row)) in nodes {
        if let Some(n) = g.node_mut(*id) {
            (n.x, n.y, n.pack) = (x + col * 320.0, y + row * 260.0, pack);
        }
    }
    if let Some(n) = g.node_mut(id) {
        n.title = String::new();
    }
    let far = nodes.iter().map(|n| n.1.0).fold(0.0, f32::max);
    g.packs.push(Pack { id: pack, parent, x, y, title: if own.trim().is_empty() { title.to_owned() } else { own }, ins, outs, io_in: (x - IO_W - 80.0, y), io_out: (x + (far + 1.0) * 320.0, y), ..Pack::default() });
}

/// How far a blur's taps reach from their middle, as the root of their mean square (pixels): `sigma` of the pixels, cut off at `reach`.
fn spread(sigma: f64, reach: i64) -> f64 {
    let taps = (-reach..=reach).map(|i| (i as f64, (-((i * i) as f64) / (2.0 * sigma * sigma)).exp()));
    let (sum, square) = taps.fold((0.0, 0.0), |(s, q), (i, t)| (s + t, q + i * i * t));
    (square / sum).sqrt()
}

/// The radius of today's blur that spreads as far as ComfyUI's did with its radius (where it was cut off) and its sigma (of that radius).
/// The two were one thing told by two numbers: with a sigma past 1 a blur came out nearly a box, which it is not any more.
fn radius_of(radius: f64, sigma: f64) -> f64 {
    let radius = radius.round().max(1.0);
    let to = spread(sigma.max(0.01) * radius, radius as i64);
    let off = |r: f64| (spread(r, (r * 2.5).ceil().max(1.0) as i64) - to).abs();
    (5..=4000).map(|k| f64::from(k) / 100.0).min_by(|a, b| off(*a).total_cmp(&off(*b))).unwrap_or(1.0)
}

/// A number wired in, times `by`: the `nth` of a node's.
fn times(g: &mut Graph, id: u64, from: (u64, usize), by: f64, nth: f32) -> (u64, usize) {
    let n = beside(g, id, Op::Math, (-280.0, 140.0 + 180.0 * nth));
    set(g, n, &[("b", json!(by)), ("op", json!("A × B")), ("round", json!("不取整"))]);
    wire(g, from, n, "a");
    (n, 0)
}

fn hex(s: &str, else_: &str) -> Value {
    parse_color(s).map_or(json!(else_), |[r, g, b]| json!(format!("#{r:02x}{g:02x}{b:02x}")))
}

pub(super) fn renew(g: &mut Graph) {
    let text = |p: &Params, k: &str| p.get(k).map(crate::form::num_text).unwrap_or_default();
    let num = |p: &Params, k: &str| p.get(k).and_then(Value::as_f64).unwrap_or(0.0);
    let on = |p: &Params, k: &str| p.get(k).and_then(Value::as_bool).unwrap_or(false);
    let values = |g: &Graph, id: u64| g.node(id).map(|n| n.params.clone()).unwrap_or_default();
    let put = |now: &mut Params, v: &[(&str, Value)]| now.extend(v.iter().map(|(k, v)| ((*k).to_owned(), v.clone())));

    // ---- Resize
    for id in of(g, Op::Scale) {
        turn(g, id, Op::Resize, &[], &[], |p, now| put(now, &[("mode", json!("宽高")), ("fit", json!(if on(p, "crop") { "裁剪" } else { "拉伸" }))]));
    }
    for id in of(g, Op::ScaleBy) {
        turn(g, id, Op::Resize, &[("scale_by", "factor")], &[], |p, now| put(now, &[("mode", json!("倍数")), ("factor", json!(num(p, "scale_by")))]));
    }
    for (op, way) in [(Op::ScalePixels, "总像素"), (Op::ScaleSide, "最长边")] {
        for id in of(g, op) {
            turn(g, id, Op::Resize, &[], &[], |_, now| put(now, &[("mode", json!(way))]));
        }
    }
    for id in of(g, Op::ResizePad) {
        // (its black was a clear one)
        turn(g, id, Op::Resize, &[("target_width", "width"), ("target_height", "height"), ("interpolation", "method")], &[], |p, now| {
            put(now, &[("mode", json!("宽高")), ("fit", json!("填充")), ("width", json!(num(p, "target_width"))), ("height", json!(num(p, "target_height"))), ("method", json!(text(p, "interpolation"))), ("color", json!(if text(p, "padding_color") == "黑" { "" } else { "#ffffff" }))]);
        });
    }

    // ---- Crop
    for (op, input, way) in [(Op::Crop, "图像", "坐标"), (Op::CropMask, "遮罩", "坐标"), (Op::CropVideo, "视频", "坐标"), (Op::CenterCrop, "图像", "居中"), (Op::RandomCrop, "图像", "随机")] {
        for id in of(g, op) {
            turn(g, id, Op::ImageCrop, &[(input, "图像")], &[], |_, now| put(now, &[("mode", json!(way))]));
        }
    }
    for id in of(g, Op::MaskBounds) {
        // (its width and height are the size of what is cut out)
        let let_out = |o: usize| g.packs.iter().any(|p| p.outs.contains(&(id, o)));
        let sized = (2..4).any(|o| !goes_to(g, id, o).is_empty() || let_out(o));
        let size = sized.then(|| beside(g, id, Op::ImageSize, (300.0, 60.0)));
        if let Some(size) = size {
            (0..2).for_each(|k| hand_out(g, (id, k + 2), (size, k)));
        }
        turn(g, id, Op::ImageCrop, &[("遮罩", "图像")], &[(0, 2), (1, 3)], |_, now| put(now, &[("mode", json!("遮罩范围"))]));
        if let Some(size) = size {
            wire(g, (id, 0), size, "图像");
        }
    }
    for id in of(g, Op::CropToMask) {
        crop_to_mask(g, id);
    }

    // ---- Rotate & Flip
    for id in of(g, Op::Rotate) {
        turn(g, id, Op::RotateFlip, &[], &[], |p, now| {
            let called = |k: &str, names: &[(&str, &str)]| json!(names.iter().find(|(then, _)| *then == text(p, k)).map_or(text(p, k), |(_, now)| (*now).to_owned()));
            put(now, &[("rotate", called("rotate", &[("不转", "不旋转")])), ("flip", called("flip", &[("不翻", "不翻转"), ("左右", "水平"), ("上下", "垂直")]))]);
        });
    }

    // ---- Expand Canvas
    for id in of(g, Op::Pad) {
        turn(g, id, Op::ExpandCanvas, &[("feathering", "feather")], &[], |p, now| put(now, &[("mode", json!("像素")), ("fill", json!("颜色")), ("color", json!("#808080")), ("feather", json!(num(p, "feathering")))]));
    }
    for id in of(g, Op::PadImage) {
        pad_image(g, id);
    }

    // ---- colours and filters
    for id in of(g, Op::Adjust) {
        // (what it did is a node each, in its order: blur, sharpen, colour; it is the last of those that do something)
        let p = values(g, id);
        let filter = |op: Op| if op == Op::GaussBlur { vec![("radius", json!(num(&p, "blur")))] } else { vec![("radius", json!(radius_of(2.0, 0.5))), ("strength", json!(num(&p, "sharpen")))] };
        let mut steps: Vec<(Op, &str, &str)> = [(Op::GaussBlur, "blur", "radius"), (Op::Unsharp, "sharpen", "strength")].into_iter().filter(|(_, key, _)| num(&p, key) > 0.0 || source(g, id, key).is_some()).collect();
        let colour = num(&p, "brightness") != 0.0 || num(&p, "contrast") != 1.0 || num(&p, "saturation") != 1.0 || on(&p, "invert") || ["brightness", "contrast", "saturation", "invert"].iter().any(|k| source(g, id, k).is_some());
        let last = if colour { None } else { steps.pop() };
        let mut before: Option<u64> = None;
        for (k, (op, key, now)) in steps.iter().enumerate() {
            let back = (steps.len() - k) as f32;
            let n = beside(g, id, *op, (-40.0 * back, -130.0 * back));
            set(g, n, &filter(*op));
            hand_in(g, (id, key), (n, now));
            match before {
                None => hand_in(g, (id, "图像"), (n, "图像")),
                Some(b) => wire(g, (b, 0), n, "图像"),
            }
            before = Some(n);
        }
        match last {
            Some((op, key, now)) => turn(g, id, op, &[(key, now)], &[], |_, v| put(v, &filter(op))),
            None => turn(g, id, Op::AdjustColor, &[], &[], |_, _| {}),
        }
        if let Some(b) = before {
            wire(g, (b, 0), id, "图像");
        }
    }
    for id in of(g, Op::ImgInvert) {
        turn(g, id, Op::AdjustColor, &[], &[], |_, now| put(now, &[("invert", json!(true))]));
    }
    for (op, now, radius) in [(Op::ImgBlur, Op::GaussBlur, "blur_radius"), (Op::ImgSharpen, Op::Unsharp, "sharpen_radius")] {
        for id in of(g, op) {
            let p = values(g, id);
            let (at, amount) = (source(g, id, radius), source(g, id, "alpha").filter(|_| op == Op::ImgSharpen));
            let (r, sigma) = (num(&p, radius), num(&p, "sigma"));
            turn(g, id, now, &[], &[], |p, now| put(now, &[("radius", json!(radius_of(r, sigma))), ("strength", json!(num(p, "alpha") * 10.0))][..if op == Op::ImgSharpen { 2 } else { 1 }]));
            // (a radius wired in: the spread grows with it; a strength of 1 was ten times what was taken away)
            if let Some(from) = at {
                let from = times(g, id, from, radius_of(8.0, sigma) / 8.0, 0.0);
                wire(g, from, id, "radius");
            }
            if let Some(from) = amount {
                let from = times(g, id, from, 10.0, 1.0);
                wire(g, from, id, "strength");
            }
        }
    }

    // ---- Composite
    for id in of(g, Op::Blend) {
        turn(g, id, Op::Layer, &[("factor", "opacity"), ("blend_mode", "")], &[], |p, now| {
            // (its difference was signed: what the layer is brighter by came out black)
            let mode = match text(p, "blend_mode").as_str() {
                "multiply" => "正片叠底",
                "screen" => "滤色",
                "overlay" => "叠加",
                "soft_light" => "柔光",
                "difference" => "减去",
                _ => "正常",
            };
            put(now, &[("blend_mode", json!(mode)), ("opacity", json!(num(p, "factor"))), ("resize_source", json!(true))]);
        });
    }
    for id in of(g, Op::Composite) {
        // (it stretched the layer to the base)
        let (base, top) = (source(g, id, "底图"), source(g, id, "上层"));
        let stretched = on(&values(g, id), "resize_source") && source(g, id, "resize_source").is_none();
        turn(g, id, Op::Layer, &[], &[], |p, now| put(now, &[("blend_mode", json!("正常")), ("opacity", json!(1.0)), ("resize_source", json!(on(p, "resize_source") && !stretched))]));
        if let (true, Some(base), Some(_)) = (stretched, base, top) {
            let (size, fit) = (beside(g, id, Op::ImageSize, (-600.0, 200.0)), beside(g, id, Op::Resize, (-300.0, 200.0)));
            set(g, fit, &[("mode", json!("宽高")), ("fit", json!("拉伸")), ("method", json!("bilinear"))]);
            wire(g, base, size, "图像");
            hand_in(g, (id, "上层"), (fit, "图像"));
            wire(g, (size, 0), fit, "width");
            wire(g, (size, 1), fit, "height");
            wire(g, (fit, 0), id, "上层");
        }
    }
    for id in of(g, Op::PorterDuff) {
        porter_duff(g, id);
    }

    // ---- Stitch Images
    for id in of(g, Op::Stitch) {
        // (on the left or above: the second first, brought to the size of the other)
        let p = values(g, id);
        let (side, matched) = (text(&p, "side"), on(&p, "match"));
        let (before, across) = (matches!(side.as_str(), "左" | "上"), matches!(side.as_str(), "左" | "右"));
        let first = source(g, id, "图像");
        let ins: &[(&str, &str)] = if before { &[("图像", "图像2"), ("图像2", "图像1")] } else { &[("图像", "图像1")] };
        let fitted = before && matched && first.is_some() && source(g, id, "match").is_none();
        turn(g, id, Op::StitchImages, ins, &[], |_, now| put(now, &[("layout", json!(if across { "横向" } else { "纵向" })), ("match", json!(matched && !fitted)), ("color", json!("#ffffff")), ("whole", json!(false))]));
        if let (true, Some(first)) = (fitted, first) {
            let (size, fit) = (beside(g, id, Op::ImageSize, (-600.0, 200.0)), beside(g, id, Op::Resize, (-300.0, 200.0)));
            set(g, fit, &[("mode", json!("宽高")), ("fit", json!("拉伸")), ("width", json!(0.0)), ("height", json!(0.0)), ("method", json!("lanczos"))]);
            wire(g, first, size, "图像");
            hand_in(g, (id, "图像1"), (fit, "图像"));
            wire(g, (size, usize::from(across)), fit, if across { "height" } else { "width" });
            wire(g, (fit, 0), id, "图像1");
        }
    }
    for id in of(g, Op::ImageGrid) {
        // (each picture was stretched to its cell)
        let p = values(g, id);
        let cell = [("cell_width", "width"), ("cell_height", "height")].map(|(k, now)| (k, now, num(&p, k), source(g, id, k)));
        let fit = beside(g, id, Op::Resize, (-300.0, 0.0));
        set(g, fit, &[("mode", json!("宽高")), ("fit", json!("拉伸")), ("method", json!("lanczos"))]);
        hand_in(g, (id, "图像"), (fit, "图像"));
        for (_, now, v, from) in cell {
            set(g, fit, &[(now, json!(v))]);
            if let Some(from) = from {
                wire(g, from, fit, now);
            }
        }
        turn(g, id, Op::StitchImages, &[("图像", "图像1"), ("padding", "spacing")], &[], |p, now| put(now, &[("layout", json!("网格")), ("spacing", json!(num(p, "padding"))), ("color", json!("#000000")), ("whole", json!(true))]));
        wire(g, (fit, 0), id, "图像1");
    }

    // ---- channels
    for (op, space) in [(Op::SplitChannels, "RGB"), (Op::RgbToYuv, "YUV")] {
        for id in of(g, op) {
            turn(g, id, Op::ChannelsSplit, &[], &[], |_, now| put(now, &[("space", json!(space))]));
        }
    }
    for id in of(g, Op::YuvToRgb) {
        turn(g, id, Op::ChannelsMerge, &[("Y", "R / Y"), ("U", "G / U"), ("V", "B / V")], &[], |_, now| put(now, &[("space", json!("YUV"))]));
    }

    // ---- masks
    for id in of(g, Op::ImageToMask) {
        turn(g, id, Op::PictureMask, &[], &[], |p, now| put(now, &[("channel", json!(match text(p, "channel").as_str() { "透明度" => "Alpha".to_owned(), c => c.to_owned() }))]));
    }
    for id in of(g, Op::ColorToMask) {
        turn(g, id, Op::PictureMask, &[], &[], |_, now| put(now, &[("channel", json!("颜色")), ("tolerance", json!(0.0))]));
    }
    // (last, when what it goes to is of now: a mask is a picture where a picture is wanted. Where a mask would stay one, or what takes it
    // is still to be renewed, the node stays, as one that hands a picture on as it is)
    for id in of(g, Op::MaskToImage) {
        let as_picture = |(n, p): &(u64, usize)| g.node(*n).is_some_and(|n| !def(n.op).cat.is_empty() && def(n.op).inputs[*p].as_which(Ty::Mask) == Ty::Image);
        let in_pack = g.packs.iter().any(|p| p.ins.iter().chain(&p.outs).any(|s| s.0 == id));
        if goes_to(g, id, 0).iter().all(as_picture) && !in_pack {
            bridge(g, id, "遮罩", 0);
        } else {
            turn(g, id, Op::AdjustColor, &[("遮罩", "图像")], &[], |_, _| {});
        }
    }
}

/// Crop Image to Mask: the picture on a colour, as much of it as its mask is there; cut out where the mask covers it (above 0.8); some room
/// around; into the size asked for, the ratio kept. (What it did besides is gone: a mask it took for a background's, white around the edge
/// and black in the middle, was turned round. One known to be so, of a picture's transparency, is turned round here.)
fn crop_to_mask(g: &mut Graph, id: u64) {
    let p = g.node(id).map(|n| n.params.clone()).unwrap_or_default();
    let num = |k: &str| p.get(k).and_then(Value::as_f64).unwrap_or(0.0);
    let (grow, room) = (num("grow_mask"), num("pad_factor"));
    let ground = hex(&p.get("background").map(crate::form::num_text).unwrap_or_default(), "#000000");
    let clear = source(g, id, "遮罩").and_then(|(f, o)| Some((g.node(f)?.op, o))).is_some_and(|s| matches!(s, (Op::SplitAlpha, 1) | (Op::ChannelsSplit | Op::SplitChannels, 3)));
    let add = |g: &mut Graph, op: Op, v: &[(&str, Value)]| {
        let n = beside(g, id, op, (0.0, 0.0));
        set(g, n, v);
        n
    };
    let mask = add(g, Op::MaskAdjust, &[("invert", json!(clear))]);
    hand_in(g, (id, "遮罩"), (mask, "遮罩"));
    let layer = add(g, Op::Layer, &[("resize_source", json!(true))]);
    let mut nodes = vec![(layer, (3.0, 0.0)), (mask, (0.0, 1.0))];
    let mut from = mask;
    if grow != 0.0 {
        from = add(g, Op::Morphology, &[("operation", json!(if grow < 0.0 { "腐蚀" } else { "膨胀" })), ("kernel_size", json!(2.0 * grow.abs() + 1.0))]);
        wire(g, (mask, 0), from, "图像");
        nodes.push((from, (1.0, 1.0)));
    }
    let around = add(g, Op::MaskAdjust, &[("invert", json!(true))]);
    let hard = add(g, Op::MaskAdjust, &[("threshold", json!(0.8))]);
    let solid = add(g, Op::SolidImage, &[("width", json!(64.0)), ("height", json!(64.0)), ("color", ground.clone())]);
    let cut = add(g, Op::ImageCrop, &[("mode", json!("遮罩范围"))]);
    nodes.extend([(solid, (2.0, 0.0)), (around, (2.0, 1.0)), (hard, (2.0, 2.0)), (cut, (4.0, 0.0))]);
    hand_in(g, (id, "图像"), (layer, "底图"));
    if let Some(color) = source(g, id, "background") {
        wire(g, color, solid, "color");
    }
    for (f, to, input) in [(from, around, "遮罩"), (from, hard, "遮罩"), (solid, layer, "上层"), (around, layer, "遮罩"), (layer, cut, "图像"), (hard, cut, "遮罩")] {
        wire(g, (f, 0), to, input);
    }
    let mut last = cut;
    if room != 1.0 || source(g, id, "pad_factor").is_some() {
        last = add(g, Op::ExpandCanvas, &[("mode", json!("倍数")), ("factor", json!(room)), ("color", ground.clone())]);
        hand_in(g, (id, "pad_factor"), (last, "factor"));
        wire(g, (cut, 0), last, "图像");
        nodes.push((last, (5.0, 0.0)));
    }
    turn(g, id, Op::Resize, &[], &[], |_, now| now.extend([("mode", json!("宽高")), ("fit", json!("填充")), ("color", ground), ("method", json!("lanczos"))].map(|(k, v)| (k.to_owned(), v))));
    wire(g, (last, 0), id, "图像");
    nodes.push((id, (6.0, 0.0)));
    packed(g, id, "按遮罩裁剪", &nodes);
}

/// Pad Image. Its feathering took the picture's edges into the colour: a layer of the colour, by the mask of what was added.
fn pad_image(g: &mut Graph, id: u64) {
    let p = g.node(id).map(|n| n.params.clone()).unwrap_or_default();
    let text = |k: &str| p.get(k).map(crate::form::num_text).unwrap_or_default();
    let num = |k: &str| p.get(k).and_then(Value::as_f64).unwrap_or(0.0);
    // (a colour it could not read was white)
    let color = if text("color").trim().trim_start_matches('#').len() == 6 { hex(&text("color"), "#ffffff") } else { json!("#ffffff") };
    let faded = text("padding_style") != "镜像" && (num("feathering") > 0.0 || source(g, id, "feathering").is_some());
    let ink = source(g, id, "color");
    turn(g, id, Op::ExpandCanvas, &[("multiplier", "factor"), ("feathering", "feather")], &[], |_, now| {
        let mode = match text("padding_type").as_str() {
            "按倍数放大" => "倍数",
            "补到倍数" => "取整到倍数",
            _ => "像素",
        };
        let fill = if text("padding_style") == "镜像" { "镜像" } else { "颜色" };
        now.extend([("mode", json!(mode)), ("factor", json!(num("multiplier"))), ("fill", json!(fill)), ("color", color.clone()), ("feather", json!(if faded { num("feathering") } else { 0.0 }))].map(|(k, v)| (k.to_owned(), v)));
    });
    if faded {
        let (solid, layer) = (beside(g, id, Op::SolidImage, (0.0, 380.0)), beside(g, id, Op::Layer, (300.0, 0.0)));
        set(g, solid, &[("width", json!(64.0)), ("height", json!(64.0)), ("color", color)]);
        set(g, layer, &[("resize_source", json!(true))]);
        hand_out(g, (id, 0), (layer, 0));
        if let Some(ink) = ink {
            wire(g, ink, solid, "color");
        }
        wire(g, (id, 0), layer, "底图");
        wire(g, (solid, 0), layer, "上层");
        wire(g, (id, 1), layer, "遮罩");
    }
}

/// Porter-Duff Image Composite: the transparency of both came in masks and went out in one.
fn porter_duff(g: &mut Graph, id: u64) {
    let mode = g.node(id).map(|n| n.text("mode")).unwrap_or_default();
    // (the destination alone, behind a source that is not there; the source alone, in a destination that is all there; nothing: a picture
    // taken out of itself)
    let (now, opacity) = match mode.as_str() {
        "ADD" => ("线性减淡（添加）", 1.0),
        "DARKEN" => ("变暗", 1.0),
        "LIGHTEN" => ("变亮", 1.0),
        "MULTIPLY" => ("正片叠底", 1.0),
        "OVERLAY" => ("叠加", 1.0),
        "SCREEN" => ("滤色", 1.0),
        "SRC_OVER" => ("正常", 1.0),
        "SRC" => ("SRC_IN", 1.0),
        "CLEAR" => ("DST_OUT", 1.0),
        "DST_ATOP" | "DST_IN" | "DST_OUT" | "DST_OVER" | "SRC_ATOP" | "SRC_IN" | "SRC_OUT" | "XOR" => (mode.as_str(), 1.0),
        _ => ("DST_OVER", 0.0),
    };
    let layer = beside(g, id, Op::Layer, (0.0, 0.0));
    set(g, layer, &[("blend_mode", json!(now)), ("opacity", json!(opacity)), ("resize_source", json!(true))]);
    let mut nodes = vec![(layer, (1.0, 0.0)), (id, (2.0, 0.0))];
    let mut joined = |g: &mut Graph, picture: &str, mask: &str, to: &str, row: f32| {
        let n = beside(g, id, Op::JoinAlpha, (0.0, 0.0));
        // (called what it is, for the pack's slots to be told apart)
        if let Some(n) = g.node_mut(n) {
            n.title = picture.to_owned();
        }
        hand_in(g, (id, picture), (n, "图像"));
        hand_in(g, (id, mask), (n, "遮罩"));
        wire(g, (n, 0), layer, to);
        nodes.push((n, (0.0, row)));
    };
    match mode.as_str() {
        "CLEAR" => {
            if let Some(from) = source(g, id, "目标") {
                wire(g, from, layer, "上层");
            }
            hand_in(g, (id, "目标"), (layer, "底图"));
        }
        "SRC" => {
            joined(g, "源", "源遮罩", "上层", 0.0);
            hand_in(g, (id, "目标"), (layer, "底图"));
        }
        _ => {
            joined(g, "源", "源遮罩", "上层", 0.0);
            joined(g, "目标", "目标遮罩", "底图", 1.0);
        }
    }
    turn(g, id, Op::SplitAlpha, &[("源", ""), ("目标", "")], &[], |_, _| {});
    wire(g, (layer, 0), id, "图像");
    nodes.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    packed(g, id, "Porter-Duff 合成", &nodes);
}
