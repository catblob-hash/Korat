//! The nodes that make pictures and videos: an encoder for each family of models, which one node is now; Vidu S3's node, which spoke or edited a
//! video by what was wired, and LongCat's that speaks; and the figures' switch for the whole of a video or a sound (a length of 0 now).

use super::*;
use Ty::{Audio as A, Image as I, Text as T, Video as Vi};

const C: Ty = Ty::Clip;
const K: Ty = Ty::Cond;
const MO: Ty = Ty::Model;
const V: Ty = Ty::Vae;

/// The encoders of before: their number, key and family, how many pictures they took, and whether they had a negative side.
const ENCODERS: [(Op, &str, &str, usize, bool); 17] = [
    (Op::EncodeQwen, "encode-qwen", "qwen", 5, true),
    (Op::EncodeMoss, "encode-moss", "moss", 5, true),
    (Op::EncodeKrea, "encode-krea", "krea", 0, true),
    (Op::EncodeAnima, "encode-anima", "anima", 0, true),
    (Op::EncodeIdeogram, "encode-ideogram", "ideogram", 4, false),
    (Op::EncodeH3, "encode-h3", "h3", 0, false),
    (Op::EncodeFlux2, "encode-flux2", "flux2", 10, true),
    (Op::EncodeFlux3, "encode-flux3", "flux3", 10, true),
    (Op::EncodeWan, "encode-wan", "wan", 4, true),
    (Op::EncodeZimage, "encode-zimage", "zimage", 0, true),
    (Op::EncodeHidream, "encode-hidream", "hidream-o1", 10, true),
    (Op::EncodeJoy, "encode-joyimage", "joyimage", 6, true),
    (Op::EncodeBoogu, "encode-boogu", "boogu", 5, true),
    (Op::EncodeLongcat, "encode-longcat", "longcat-image", 1, true),
    (Op::EncodeRestorer, "encode-realrestorer", "realrestorer", 1, true),
    (Op::EncodeErnie, "encode-ernie", "ernie-image", 0, true),
    (Op::EncodeLtx, "encode-ltx", "ltx", 1, true),
];

pub(super) const RENAMED: &[Renamed] = &[];
pub(super) const GONE: &[Gone] = &[(Op::TalkFigure, &["precision"]), (Op::MoveFigure, &["whole"]), (Op::DanceFigure, &["whole"])];

pub(super) fn defs(v: &mut Vec<Def>) {
    let text = |key, label| W::Text { key, label, multiline: true, def: "" };
    for (op, key, family, pictures, negative) in ENCODERS {
        let mut inputs = Vec::new();
        if family != "hidream-o1" {
            inputs.push(slot_of("文本编码器", C).k("te"));
        }
        if pictures > 0 && family != "hidream-o1" {
            inputs.push(slot_of("VAE", V).k("vae"));
        }
        inputs.extend(super::pictures(pictures));
        match family {
            "moss" => inputs.extend([slot_of("颜色图", I).k("color"), slot_of("深度图", I).k("depth")]),
            "wan" => inputs.extend([slot_of("末帧", I).k("last_image"), slot_of("视频", Vi).k("video")]),
            _ => {}
        }
        inputs.push(widget_in("提示词", T, "prompt").k("prompt"));
        // (MiniMax H3's read words alone at first: the rest came behind them)
        if family == "h3" {
            inputs.extend([slot_of("VAE", V).k("vae"), slot_of("首帧", I).k("first_image"), slot_of("末帧", I).k("last_image")]);
            inputs.extend(["image_1", "image_2", "image_3", "image_4", "image_5", "image_6", "image_7", "image_8", "image_9"].map(|k| slot_of(k, I).k(k)));
            inputs.extend(["video_1", "video_2", "video_3"].map(|k| slot_of(k, Vi).k(k)));
            inputs.extend(["audio_1", "audio_2", "audio_3"].map(|k| slot_of(k, A).k(k)));
        }
        let mut widgets = vec![text("prompt", "提示词")];
        if negative {
            inputs.push(widget_in("负面提示词", T, "negative").k("negative"));
            widgets.push(text("negative", "负面提示词"));
        }
        let float = |key, max, step, def| W::Float { key, label: key, min: 0.0, max, step, def };
        let toggle = |key, def| W::Toggle { key, label: key, def };
        match family {
            "moss" => widgets.extend([W::Combo { key: "edit_format", label: "edit_format", src: Src::Fixed(EDIT_FORMATS), def: "moss_edit" }, float("control_strength", 2.0, 0.05, 1.0), float("control_start", 1.0, 0.01, 0.0), float("control_end", 1.0, 0.01, 1.0)]),
            "ideogram" => widgets.push(toggle("snapback", true)),
            "longcat-image" | "ernie-image" => widgets.push(toggle("rewrite", false)),
            _ => {}
        }
        let mut outputs = vec![slot_of("正条件", K)];
        if negative {
            outputs.push(slot_of("负条件", K));
        }
        v.push(was(op, key, inputs, outputs, widgets));
    }
    let number = |key, max, step, def| W::Float { key, label: key, min: 0.0, max, step, def };
    let whole = W::Toggle { key: "whole", label: "whole", def: true };
    let seed = W::Int { key: "seed", label: "seed", min: 0.0, max: SEED_MAX, step: 1.0, def: 0.0 };
    let combo = |key, src, def| W::Combo { key, label: key, src: Src::Fixed(src), def };
    let words = |key: &'static str| widget_in(key, T, key).k(key);
    let mut inputs: Vec<SlotDef> = [("model", MO), ("refiner", MO), ("te", C), ("vae", V), ("audio_vae", V), ("speech", V), ("lightvae", V)].map(|(k, ty)| slot_of(k, ty).k(k)).to_vec();
    inputs.extend(super::pictures(3));
    inputs.extend([slot_of("video", Vi).k("video"), slot_of("audio", A).k("audio"), words("prompt")]);
    v.push(was(Op::VideoVidu, "video-vidu", inputs, vec![slot_of("video", Vi)], vec![text("prompt", "prompt"), whole, number("seconds", 60.0, 0.5, 5.0), combo("preset", VIDU_PRESETS, "512"), seed]));
    let mut inputs: Vec<SlotDef> = [("model", MO), ("te", C), ("vae", V), ("image", I), ("audio", A)].map(|(k, ty)| slot_of(k, ty).k(k)).to_vec();
    inputs.extend([words("prompt"), words("negative"), slot_of("audio_2", A).k("audio_2")]);
    let widgets = vec![text("prompt", "prompt"), text("negative", "negative"), W::Toggle { key: "in_turn", label: "in_turn", def: false }, combo("size", &["480p", "720p"], "480p"), whole, number("seconds", 600.0, 0.5, 5.0), number("steps", 200.0, 1.0, 0.0), number("cfg", 20.0, 0.1, 0.0), number("cfg_sound", 20.0, 0.1, 0.0), seed];
    v.push(was(Op::TalkFigure, "talking-figure", inputs, vec![slot_of("video", Vi)], widgets));
}

/// All of a video or a sound is a length of 0 now.
fn whole(had: &Params, now: &mut Params) {
    if had.get("whole").and_then(Value::as_bool) == Some(true) {
        now.insert("seconds".into(), json!(0.0));
    }
    now.remove("whole");
}

pub(super) fn renew(g: &mut Graph) {
    for (op, _, family, ..) in ENCODERS {
        for id in of(g, op) {
            // (it knew which of its models it was for; MiniMax H3's was for its videos where it was given what only those read)
            let film = family == "h3" && made::FILM.iter().any(|k| source(g, id, k).is_some());
            let had = g.node(id).map(|n| n.family()).filter(|f| encoder_family(f) == encoder_family(family)).unwrap_or(if film { "h3v" } else { family }.to_owned());
            made::behind(g, id);
            turn(g, id, made::encoder(&had), &[], &[], |_, now| {
                now.insert(FAM_KEY.into(), json!(had));
            });
        }
    }
    // (a text generation's list of pictures for every question had a slot of its own: they are all together where one was wired)
    for id in of(g, Op::TextGen) {
        let Some(from) = source(g, id, "images") else { continue };
        let free = ["image_1", "image_2", "image_3", "image_4"].into_iter().find(|k| source(g, id, k).is_none());
        if let Some(free) = free {
            wire(g, from, id, free);
            set(g, id, &[(TOGETHER, json!(true))]);
            if let Some(p) = port(Op::TextGen, "images") {
                g.disconnect(id, p);
            }
        }
    }
    // (it edited the video that was wired, else spoke the sound)
    for id in of(g, Op::VideoVidu) {
        let edits = source(g, id, "video").is_some();
        turn(g, id, if edits { Op::EditVideo } else { Op::Avatar }, if edits { &[] } else { &[("image_1", "image")] }, &[], |had, now| {
            whole(had, now);
            now.insert(FAM_KEY.into(), json!("vidu"));
        });
    }
    for id in of(g, Op::TalkFigure) {
        turn(g, id, Op::Avatar, &[], &[], |had, now| {
            whole(had, now);
            now.insert(FAM_KEY.into(), json!("longcat-avatar"));
        });
    }
    for n in g.nodes.iter_mut().filter(|n| matches!(n.op, Op::MoveFigure | Op::DanceFigure) && n.params.contains_key("whole")) {
        let had = n.params.clone();
        whole(&had, &mut n.params);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use old::smp;

    #[test]
    fn an_encoder_of_a_family_is_the_one_encoder_and_keeps_all_it_had() {
        for (op, key, family, pictures, negative) in ENCODERS {
            let mut g = Graph::default();
            let (te, vae, pic, word) = (g.add(Op::LoadTe, 0.0, 0.0), g.add(Op::LoadVae, 0.0, 0.0), g.add(Op::LoadImage, 0.0, 0.0), g.add(Op::LoadFolder, 0.0, 0.0));
            let (enc, smp) = (g.add(op, 300.0, 40.0), g.add(Op::Sample, 700.0, 0.0));
            set(&mut g, enc, &[("prompt", json!("a cat")), ("negative", json!("a dog")), ("precision", json!({"te.w": "int8", "te.a": "fp16"})), ("control_strength", json!(0.5)), ("snapback", json!(false)), ("rewrite", json!(true))]);
            for (from, input) in [((te, 0), "te"), ((vae, 0), "vae"), ((pic, 0), "image_1"), ((word, 1), "prompt")] {
                wire(&mut g, from, enc, input);
            }
            if pictures > 0 {
                wire(&mut g, (pic, 0), enc, &format!("image_{pictures}"));
            }
            g.connect(enc, 0, smp, smp::pos()).unwrap();
            if negative {
                g.connect(enc, 1, smp, smp::neg()).unwrap();
            }
            set(&mut g, te, &[(line::ARGS, json!(""))]);
            super::super::renew(&mut g);
            let n = g.node(enc).unwrap();
            assert_eq!((n.op, n.family(), n.x, n.y, n.text("prompt")), (Op::Encode, family.to_owned(), 300.0, 40.0, "a cat".to_owned()), "{key}");
            assert!(!n.params.contains_key("precision") && !n.params.contains_key("activation"), "{key}");
            // (what it computed in is its loader's now; HiDream has no text encoder of its own)
            assert_eq!(g.node(te).unwrap().text(line::ARGS), if family == "hidream-o1" { "" } else { "--act fp16" }, "{key}");
            assert_eq!(source(&g, enc, "te"), (family != "hidream-o1").then_some((te, 0)), "{key}");
            // (MiniMax H3's took them behind its words)
            let sees = pictures > 0 || family == "h3";
            assert_eq!(source(&g, enc, "vae"), (sees && family != "hidream-o1").then_some((vae, 0)), "{key}");
            assert_eq!(source(&g, enc, "image_1"), sees.then_some((pic, 0)), "{key}");
            if pictures > 0 {
                assert_eq!(source(&g, enc, &format!("image_{pictures}")), Some((pic, 0)), "{key}");
            }
            assert_eq!(source(&g, enc, "prompt"), Some((word, 1)), "{key}");
            assert_eq!((g.input_of(smp, smp::pos()), g.input_of(smp, smp::neg())), (Some((enc, 0)), negative.then_some((enc, 1))), "{key}");
            // (the backend goes by the family's encoder: the same one, where there is such a family)
            if let Some(encoder) = library::active().families[family]["encoder"].as_str() {
                assert_eq!(encoder, key.strip_prefix("encode-").unwrap());
            }
        }
    }

    #[test]
    fn vidu_speaks_or_edits_by_what_was_wired() {
        let mut g = Graph::default();
        let (model, pic, film, voice, out) = (g.add(Op::LoadModel, 0.0, 0.0), g.add(Op::LoadImage, 0.0, 0.0), g.add(Op::LoadVideo, 0.0, 0.0), g.add(Op::LoadAudio, 0.0, 0.0), g.add(Op::Preview, 0.0, 0.0));
        let (speaks, edits, talks) = (g.add(Op::VideoVidu, 0.0, 0.0), g.add(Op::VideoVidu, 0.0, 0.0), g.add(Op::TalkFigure, 0.0, 0.0));
        for id in [speaks, edits] {
            wire(&mut g, (model, 0), id, "model");
            wire(&mut g, (model, 0), id, "refiner");
            wire(&mut g, (pic, 0), id, "image_1");
            wire(&mut g, (pic, 0), id, "image_2");
            set(&mut g, id, &[("prompt", json!("hello")), ("preset", json!("720p")), ("seconds", json!(6.0))]);
        }
        wire(&mut g, (voice, 0), speaks, "audio");
        wire(&mut g, (film, 0), edits, "video");
        set(&mut g, edits, &[("whole", json!(false))]);
        wire(&mut g, (voice, 0), talks, "audio");
        wire(&mut g, (pic, 0), talks, "image");
        set(&mut g, talks, &[("cfg_sound", json!(3.0)), ("whole", json!(false)), ("seconds", json!(9.0))]);
        g.connect(speaks, 0, out, 0).unwrap();
        super::super::renew(&mut g);
        let at = |id: u64, k: &str| g.node(id).unwrap().params.get(k).cloned();
        assert_eq!([speaks, edits, talks].map(|id| g.node(id).unwrap().op), [Op::Avatar, Op::EditVideo, Op::Avatar]);
        assert_eq!((source(&g, speaks, "image"), source(&g, speaks, "image_2"), source(&g, speaks, "audio"), source(&g, speaks, "refiner")), (Some((pic, 0)), Some((pic, 0)), Some((voice, 0)), Some((model, 0))));
        assert_eq!((source(&g, edits, "image_1"), source(&g, edits, "video"), source(&g, talks, "image")), (Some((pic, 0)), Some((film, 0)), Some((pic, 0))));
        assert_eq!((at(speaks, "seconds"), at(edits, "seconds"), at(talks, "seconds"), at(talks, "cfg_sound")), (Some(json!(0.0)), Some(json!(6.0)), Some(json!(9.0)), Some(json!(3.0))));
        assert_eq!((at(speaks, "preset"), at(speaks, "whole")), (Some(json!("720p")), None));
        assert_eq!(g.input_of(out, 0), Some((speaks, 0)));
        // (whose model runs it is what the backend goes by)
        assert_eq!([speaks, edits, talks].map(|id| g.node(id).unwrap().family()), ["vidu", "vidu", "longcat-avatar"]);
    }
}
