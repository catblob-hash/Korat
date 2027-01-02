//! The vision, speech, music, motion and 3D nodes of before 12-24: a vision node had an input for pictures and one for a video, with outputs of
//! each; what renders was a node for each kind of thing and way of looking.

use super::*;
use crate::graph::defs::widget_in;

pub(super) const RENAMED: &[Renamed] = &[
    (Op::MakeMusic, "task", &[("从头生成", "文生音乐"), ("改编", "翻唱"), ("重做一段", "局部重绘"), ("提取一轨", "提取音轨"), ("加一轨", "添加音轨"), ("配伴奏", "生成伴奏")]),
    (Op::MakeSound, "task", &[("从头生成", "文生音效"), ("改编", "音频转音频"), ("重做一段", "局部重绘"), ("提取一轨", "提取音轨"), ("加一轨", "添加音轨"), ("配伴奏", "生成伴奏")]),
    (Op::MeshTransform, "mirror", &[("不翻", "无"), ("左右", "X"), ("上下", "Y"), ("前后", "Z")]),
    (Op::MeshNormalize, "origin", &[("正中", "几何中心")]),
    (Op::MeshSplit, "by", &[("零件", "部件"), ("连着的块", "松散块")]),
    (Op::MeshNormals, "mode", &[("按夹角", "按角度"), ("全部平滑", "平滑"), ("全部硬边", "平直")]),
    (Op::MeshTexture, "wrap", &[("原来的 UV", "原有 UV"), ("六面投影", "立方体投影")]),
    (Op::MeshPrimitive, "shape", &[("方块", "立方体"), ("球", "球体"), ("圆柱", "圆柱体"), ("圆锥", "圆锥体"), ("圆环", "圆环体")]),
    (Op::SplatConvert, "up", UPS),
];
const UPS: &[(&str, &str)] = &[("照文件", "Y"), ("倒过来", "-Y"), ("Z 朝上", "Z")];

/// (the kinds that keep their key, their seed beside the steps now)
pub(super) fn inputs_then(op: Op) -> Option<&'static [&'static str]> {
    Some(match op {
        Op::MakeMusic => &["model", "text", "lyrics", "negative", "source", "reference", "start", "end", "more", "strength", "seconds", "bpm", "takes", "steps", "guidance", "seed", "tracks", "plan", "track", "key", "meter", "language"],
        Op::MakeSound => &["model", "text", "negative", "source", "start", "end", "more", "strength", "seconds", "takes", "steps", "guidance", "seed", "tracks", "track"],
        Op::TextMotion => &["model", "text", "seconds", "takes", "steps", "guidance", "seed"],
        _ => return None,
    })
}

pub(super) fn defs(v: &mut Vec<Def>) {
    const WORDS: Src = Src::Fixed(&[]);
    use Ty::{Audio as A, File as F, Image as I, Mask as K, Mesh as M, Motion as Mo, Splat as S, Text as T, Video as V};
    let to = |key, ty| slot_of("", ty).k(key);
    let gives = |of: &[Ty]| of.iter().map(|t| slot_of("", *t)).collect::<Vec<_>>();
    let num = |key, def| W::Float { key, label: "", min: f64::MIN, max: f64::MAX, step: 1.0, def };
    let on = |key, def| W::Toggle { key, label: "", def };
    let words = |key| W::Text { key, label: "", multiline: true, def: "" };
    let of = |key, def| W::Combo { key, label: "", src: WORDS, def };
    // (`precision`: no widget, a value it kept)
    let kept = |key| W::Button { key, label: "" };
    let vision = || slot_of("", Ty::Vision).k("model");
    v.push(was(Op::OldUpscale, "upscale-ksr", vec![to("model", Ty::Model), to("vae", Ty::Vae), to("image", I), to("video", V)], gives(&[I, V]), vec![of("scale", "2"), num("creativity", 4.0), num("seed", 0.0), kept("precision")]));
    v.push(was(Op::OldDepth, "vision-depth", vec![vision(), to("image", I), to("video", V)], gives(&[I, V, F]), vec![of("near", "白"), num("from", 0.0), num("to", 1.0), kept("precision")]));
    let mut scene = vec![vision()];
    scene.extend(["image_1", "image_2", "image_3", "image_4", "image_5", "image_6", "image_7", "image_8"].map(|k| to(k, I)));
    scene.push(to("video", V));
    v.push(was(Op::OldGeometry, "vision-geometry", scene, gives(&[S, F, I, V]), vec![num("drop", 40.0), num("points", 1_000_000.0), kept("precision")]));
    v.push(was(
        Op::OldSegment,
        "vision-segment",
        vec![vision(), to("image", I), to("video", V)],
        gives(&[K, V, T, I, V]),
        vec![words("words"), kept("marks"), on("like", false), on("merge", true), num("score", 0.5), kept("precision")],
    ));
    v.push(was(Op::OldPoses, "vision-poses", vec![vision(), to("image", I), to("video", V)], gives(&[I, V, Mo]), vec![on("hands", true), on("face", true), num("score", 0.3)]));
    v.push(was(
        Op::OldBody,
        "vision-body",
        vec![vision(), to("image", I), to("video", V), to("mask", K)],
        gives(&[M, Mo, Mo, F]),
        vec![num("most", 0.0), num("score", 0.5), on("hands", true), num("fov", 0.0), num("smooth", 0.0), kept("precision")],
    ));
    v.push(was(Op::OldMatte, "vision-matte", vec![vision(), to("image", I), to("mask", K), to("video", V), to("mask_video", V)], gives(&[I, K, V, V]), vec![on("colours", true), kept("precision")]));
    let own = |key| SlotDef { key, ..widget_in("", T, key) };
    let speech = || slot_of("", Ty::Speech).k("model");
    v.push(was(
        Op::OldSpeak,
        "speak",
        vec![speech(), own("text"), to("audio", A), own("ref_text"), own("described"), own("manner")],
        gives(&[A]),
        vec![
            words("text"), words("ref_text"), words("described"), W::Combo { key: "named", label: "", src: Src::Fixed(&[]), def: "" }, words("manner"), W::Combo { key: "language", label: "", src: Src::Fixed(&[]), def: "自动" }, of("sex", "自动"), of("age", "自动"),
            of("pitch", "自动"), of("accent", "自动"), on("whisper", false), num("duration", 0.0), num("speed", 1.0), num("steps", 32.0), num("flow", 10.0), num("guidance", 2.0), num("temperature", 0.9), num("seed", 0.0), kept("precision"),
        ],
    ));
    v.push(was(
        Op::OldTranscribe,
        "transcribe",
        vec![speech(), to("audio", A), to("video", V), own("context")],
        gives(&[T, F]),
        vec![W::Combo { key: "language", label: "", src: Src::Fixed(&[]), def: "自动" }, words("context"), on("translate", false), of("delay", "480"), kept("precision")],
    ));
    v.push(was(
        Op::OldPictureAsset,
        "picture-asset",
        vec![slot_of("", Ty::Maker).k("model"), to("image", I), to("mask", K), to("camera", F)],
        gives(&[M, S]),
        vec![
            W::Combo { key: "resolution", label: "", src: Src::Fixed(&[]), def: "" }, num("faces", 1_000_000.0), of("texture", "4096"), on("closed", true), num("splats", 262_144.0), of("format", "glb"), of("splat_format", "ply"), num("steps", 0.0), num("seed", 0.0),
            kept("precision"),
        ],
    ));
    let camera = || vec![num("yaw", 35.0), num("pitch", 18.0), num("zoom", 1.0)];
    let size = || vec![num("width", 1024.0), num("height", 1024.0)];
    v.push(was(Op::MeshRender, "mesh-render", vec![slot_of("3D 模型", M)], gives(&[I, K, I, I]), [size(), camera(), vec![of("shade", "贴图"), words("backdrop"), on("flat", false)]].concat()));
    v.push(was(Op::MeshViews, "mesh-views", vec![slot_of("3D 模型", M)], gives(&[I; 6]), vec![num("side", 1024.0), of("shade", "贴图"), words("backdrop"), on("flat", true)]));
    v.push(was(
        Op::MeshTurntable,
        "mesh-turntable",
        vec![slot_of("3D 模型", M)],
        gives(&[V]),
        vec![num("side", 768.0), num("seconds", 6.0), num("fps", 30.0), num("pitch", 15.0), of("shade", "贴图"), W::Color { key: "background", label: "", def: "#000000" }],
    ));
    v.push(was(Op::SplatRender, "splat-render", vec![slot_of("高斯泼溅", S)], gives(&[I, K, I]), [size(), camera(), vec![of("up", "照文件"), words("backdrop")]].concat()));
    v.push(was(Op::MotionRender, "motion-render", vec![slot_of("动作", Mo)], gives(&[V]), [vec![num("side", 768.0), num("fps", 30.0)], camera(), vec![W::Color { key: "background", label: "", def: "#000000" }]].concat()));
}

/// Which outputs of a node of before that took pictures and a video apart are which of now: with pictures, with a video.
type Outs = &'static [(usize, usize)];
const APART: [(Op, Op, Outs, Outs); 7] = [
    (Op::OldUpscale, Op::Upscale, &[(0, 0)], &[(1, 0)]),
    (Op::OldDepth, Op::VisionDepth, &[(0, 0), (2, 1)], &[(1, 0), (2, 1)]),
    (Op::OldGeometry, Op::VisionGeometry, &[(0, 0), (1, 1), (2, 2)], &[(0, 0), (1, 1), (3, 2)]),
    (Op::OldSegment, Op::VisionSegment, &[(0, 0), (2, 1), (3, 2)], &[(1, 0), (2, 1), (4, 2)]),
    (Op::OldPoses, Op::VisionPoses, &[(0, 0), (2, 1)], &[(1, 0), (2, 1)]),
    (Op::OldBody, Op::VisionBody, &[(0, 0), (2, 2), (3, 3)], &[(0, 0), (1, 1), (2, 2), (3, 3)]),
    (Op::OldMatte, Op::VisionMatte, &[(0, 0), (1, 1)], &[(2, 0), (3, 1)]),
];

pub(super) fn renew(g: &mut Graph) {
    for (old, new, still, film) in APART {
        for id in of(g, old) {
            let first = if old == Op::OldGeometry { "image_1" } else { "image" };
            let pictures = source(g, id, first).is_some();
            // (a scene was made of its pictures where both were wired)
            if pictures && source(g, id, "video").is_some() && old != Op::OldGeometry {
                apart(g, id, still, film);
            }
            if !pictures && source(g, id, "video").is_some() {
                seen(g, id, new, &[(first, ""), ("video", first), ("mask", ""), ("mask_video", "mask")], film);
            } else {
                seen(g, id, new, &[], still);
            }
        }
    }
    for id in of(g, Op::OldTranscribe) {
        // (with both wired it did not run)
        let ins: &[(&str, &str)] = if source(g, id, "audio").is_none() { &[("audio", ""), ("video", "audio")] } else { &[] };
        turn(g, id, Op::Transcribe, ins, &[], |_, _| {});
    }
    for id in of(g, Op::OldSpeak) {
        speak(g, id);
    }
    for id in of(g, Op::OldPictureAsset) {
        asset(g, id);
    }
    for id in of(g, Op::MeshRender) {
        turn(g, id, Op::Render3d, &[("backdrop", "background")], &[], over);
    }
    for id in of(g, Op::SplatRender) {
        turn(g, id, Op::Render3d, &[("高斯泼溅", "3D 模型"), ("backdrop", "background")], &[], |was, now| {
            over(was, now);
            let up = text(was, "up");
            now.insert("up".into(), json!(UPS.iter().find(|u| u.0 == up).map_or("Y", |u| u.1)));
        });
    }
    for id in of(g, Op::MeshViews) {
        views(g, id);
    }
    // (it began with the front)
    for (op, yaw) in [(Op::MeshTurntable, Some(0.0)), (Op::MotionRender, None)] {
        for id in of(g, op) {
            square(g, id, Op::Render3dVideo, &[("动作", "3D 模型")], &[], |_, now| {
                now.extend(yaw.map(|v| ("yaw".to_owned(), json!(v))));
            });
        }
    }
}

fn text(p: &Params, key: &str) -> String {
    p.get(key).map(form::num_text).unwrap_or_default()
}

/// A vision node as it is now, seeing one kind of thing.
fn seen(g: &mut Graph, id: u64, op: Op, ins: &[(&str, &str)], outs: Outs) {
    // (a motion that only a video's body has: a wire from it with pictures led nowhere)
    turn(g, id, op, ins, outs, |_, _| {});
}

/// The same node again beside it: its values, its name, what is wired into it.
pub(super) fn again(g: &mut Graph, id: u64, down: f32) -> Option<u64> {
    let (op, params, title) = g.node(id).map(|n| (n.op, n.params.clone(), n.title.clone()))?;
    let new = beside(g, id, op, (40.0, down));
    let n = g.node_mut(new)?;
    (n.params, n.title) = (params, title);
    for w in g.wires.clone().into_iter().filter(|w| w.to == id) {
        let _ = g.connect(w.from, w.out, new, w.port);
    }
    for p in &mut g.packs {
        let let_in: Vec<_> = p.ins.iter().filter(|s| s.0 == id).map(|s| (new, s.1)).collect();
        p.ins.extend(let_in);
    }
    Some(new)
}

/// What an output's wires led to, and the packs it was let out of, is another's now.
fn hand_on(g: &mut Graph, from: (u64, usize), to: (u64, usize)) {
    for w in g.wires.iter_mut().filter(|w| (w.from, w.out) == from) {
        (w.from, w.out) = to;
    }
    for at in g.packs.iter_mut().flat_map(|p| &mut p.outs).filter(|at| **at == from) {
        *at = to;
    }
}

/// Whether something takes an output: a wire, or a pack that lets it out.
fn used(g: &Graph, id: u64, out: usize) -> bool {
    g.wires.iter().any(|w| (w.from, w.out) == (id, out)) || g.packs.iter().any(|p| p.outs.contains(&(id, out)))
}

/// A node with pictures and a video becomes two, one of each. An output that had something of both is a list of both.
fn apart(g: &mut Graph, id: u64, still: Outs, film: Outs) {
    let Some(new) = again(g, id, 420.0) else { return };
    for (n, gone) in [(id, ["video", "mask_video"]), (new, ["image", "mask"])] {
        let ports: Vec<usize> = gone.into_iter().filter_map(|k| input_at(g.node(n)?.op, k)).collect();
        ports.into_iter().for_each(|p| g.disconnect(n, p));
    }
    for (k, _) in film {
        if !still.iter().any(|s| s.0 == *k) {
            hand_on(g, (id, *k), (new, *k));
        } else if used(g, id, *k) {
            let both = beside(g, id, Op::ListMake, (380.0, 420.0));
            hand_on(g, (id, *k), (both, 0));
            let _ = g.connect(id, *k, both, 0);
            let _ = g.connect(new, *k, both, 1);
        }
    }
    g.sync_wired();
    let to = APART.iter().find(|v| g.node(new).is_some_and(|n| n.op == v.0)).map(|v| v.1);
    if let Some(op) = to {
        seen(g, new, op, &[("image", ""), ("video", "image"), ("mask", ""), ("mask_video", "mask")], film);
    }
}

/// OmniVoice and VoxCPM2 had steps of their own each: they are one option now, 0 the model's own.
fn speak(g: &mut Graph, id: u64) {
    let model = source(g, id, "model").and_then(|(f, _)| g.node(f)).map(|l| l.text("model").to_lowercase()).unwrap_or_default();
    let vox = model.contains("voxcpm");
    let by_wire = [source(g, id, "steps").is_some(), source(g, id, "flow").is_some()];
    let ins: &[(&str, &str)] = if by_wire[1] && (vox || !by_wire[0]) { &[("steps", ""), ("flow", "steps")] } else { &[("flow", "")] };
    turn(g, id, Op::Speak, ins, &[], |was, now| {
        let of = |key: &str, own: f64| was.get(key).and_then(Value::as_f64).filter(|v| *v != own);
        let (omni, flow) = (of("steps", 32.0), of("flow", 10.0));
        now.insert("steps".into(), json!(if vox { flow } else { omni.or(flow) }.unwrap_or(0.0)));
    });
}

/// The file's format is what saves it or converts it now.
fn asset(g: &mut Graph, id: u64) {
    let (mesh, splats) = g.node(id).map(|n| (n.text("format"), n.text("splat_format"))).unwrap_or_default();
    if mesh == "ply" {
        for (to, _) in goes_to(g, id, 0) {
            if let Some(n) = g.node_mut(to).filter(|n| n.op == Op::SaveAny && n.text("mesh_format") == n_save::AS_IS) {
                n.params.insert("mesh_format".into(), json!("ply"));
            }
        }
    }
    if splats == "spz" && used(g, id, 1) {
        let to = beside(g, id, Op::SplatConvert, (360.0, 0.0));
        set(g, to, &[("format", json!("spz"))]);
        hand_on(g, (id, 1), (to, 0));
        let _ = g.connect(id, 1, to, 0);
    }
    turn(g, id, Op::PictureAsset, &[], &[], |_, _| {});
}

/// A picture's background goes by the name a video's has.
fn over(was: &Params, now: &mut Params) {
    if let Some(v) = was.get("backdrop") {
        now.insert("background".into(), v.clone());
    }
}

/// A node with one side for both of its sizes.
fn square(g: &mut Graph, id: u64, op: Op, ins: &[(&str, &str)], outs: &[(usize, usize)], values: impl FnOnce(&Params, &mut Params)) {
    let side = source(g, id, "side");
    let ins: Vec<(&str, &str)> = ins.iter().copied().chain([("side", "width"), ("backdrop", "background")]).collect();
    turn(g, id, op, &ins, outs, |was, now| {
        if let Some(v) = was.get("side") {
            now.extend(["width", "height"].map(|k| (k.to_owned(), v.clone())));
        }
        over(was, now);
        values(was, now);
    });
    if let Some(from) = side {
        wire(g, from, id, "height");
    }
}

/// Six views had an output each: each that went somewhere is a view of its own.
fn views(g: &mut Graph, id: u64) {
    const SIX: [(f32, f32); 6] = [(0.0, 0.0), (-90.0, 0.0), (180.0, 0.0), (90.0, 0.0), (0.0, 90.0), (0.0, -90.0)];
    let seen: Vec<usize> = (0..6).filter(|k| used(g, id, *k)).collect();
    let mut all = vec![(id, seen.first().copied())];
    for (i, k) in seen.iter().enumerate().skip(1) {
        let Some(new) = again(g, id, i as f32 * 60.0) else { return };
        hand_on(g, (id, *k), (new, *k));
        all.push((new, Some(*k)));
    }
    for (n, k) in all {
        square(g, n, Op::Render3d, &[], &[(k.unwrap_or(0), 0)], |_, now| match k {
            Some(k) => now.extend([("yaw".to_owned(), json!(SIX[k].0)), ("pitch".to_owned(), json!(SIX[k].1))]),
            None => drop(now.insert("views".into(), json!("六视图"))),
        });
    }
}

#[cfg(test)]
#[path = "models_tests.rs"]
mod tests;
