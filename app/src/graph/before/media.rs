//! What saved, the video's and the audio's nodes whose slots or options changed.

use super::*;
use crate::graph::W;
use crate::graph::defs::{opt, slot_of};

pub(super) const RENAMED: &[Renamed] = &[
    (Op::FadeAudio, "curve", &[("平滑", "等功率"), ("直线", "线性")]),
    (Op::Spectrogram, "axis", &[("均匀", "线性")]),
    (Op::EmptyAudio, "channels", &[("1", "单声道"), ("2", "立体声")]),
    (Op::SaveMesh, "format", &[("原样", "原格式")]),
    (Op::SubtitleShift, "format", &[("原样", "原格式")]),
];

/// The inputs of nodes whose options stand in another order now, as they were numbered.
pub(super) const THEN: &[(Op, &[&str])] = &[(Op::MidiTranspose, &["MIDI", "half_tones", "speed"])];

const TRACKS: [&str; 8] = ["音频1", "音频2", "音频3", "音频4", "音频5", "音频6", "音频7", "音频8"];
const LEVELS: [&str; 8] = ["db_1", "db_2", "db_3", "db_4", "db_5", "db_6", "db_7", "db_8"];

fn starts(key: &'static str, def: &'static str) -> W {
    W::Text { key, label: "", multiline: false, def }
}

fn text(key: &'static str) -> W {
    W::Text { key, label: "", multiline: false, def: "" }
}
fn number(key: &'static str, def: f64) -> W {
    W::Float { key, label: "", min: -1e9, max: 1e9, step: 1.0, def }
}
fn choice(key: &'static str, def: &'static str) -> W {
    W::Combo { key, label: "", src: Src::Fixed(&[]), def }
}
fn toggle(key: &'static str, def: bool) -> W {
    W::Toggle { key, label: "", def }
}

pub(super) fn defs(v: &mut Vec<Def>) {
    use Ty::{Audio as A, File as F, Image as I, Mesh as M, Number as N, Text as T, Video as V};
    let (image, video, audio, words) = (slot_of("图像", I), slot_of("视频", V), slot_of("音频", A), slot_of("文本", T));
    // (what they had saved shows on them still)
    let saved = |d: Def| Def { preview: true, ..d };
    v.extend([
        saved(was(Op::Save, "save", vec![opt("图像", I), opt("视频", V), opt("文本", T)], vec![], vec![starts("prefix", "Korat")])),
        saved(was(Op::SaveText, "save-text", vec![words], vec![words], vec![starts("prefix", "Korat"), choice("format", "txt")])),
        saved(was(
            Op::SaveAnimated,
            "save-animated",
            vec![image],
            vec![],
            vec![starts("prefix", "Korat"), choice("format", "webp"), number("fps", 6.0), toggle("lossless", true), number("quality", 80.0), choice("webp_method", "默认"), number("compress_level", 4.0)],
        )),
        was(Op::SaveFolder, "save-folder", vec![image, opt("文本", T)], vec![], vec![starts("folder_name", "dataset"), starts("filename_prefix", "image"), choice("mode", "覆盖")]),
        saved(was(Op::SaveAudio, "save-audio", vec![audio], vec![], vec![starts("prefix", "Korat"), choice("format", "flac"), choice("mp3_quality", "V0"), choice("opus_quality", "128k")])),
        saved(was(Op::SaveVideo, "save-video", vec![video], vec![], vec![starts("prefix", "Korat"), choice("container", "mp4"), choice("codec", "自动"), number("crf", 18.0)])),
        saved(was(Op::SaveMesh, "save-mesh", vec![slot_of("3D 模型", M)], vec![], vec![starts("prefix", "Korat"), choice("format", "原格式")])),
        saved(was(Op::SaveFile, "save-file", vec![slot_of("文件", F)], vec![], vec![starts("prefix", "Korat")])),
        was(Op::VideoFrames, "video-frames", vec![video], vec![image], vec![number("start", 0.0), number("every", 1.0), number("max", 1.0)]),
        was(Op::VideoParts, "video-parts", vec![video], vec![image, audio, slot_of("帧率", N)], vec![]),
        was(Op::SampleFrames, "sample-frames", vec![video], vec![video], vec![number("num_frames", 16.0), choice("strategy", "均匀"), number("seed", 0.0)]),
        was(Op::TrimVideo, "trim-video", vec![video], vec![video], vec![number("start_time", 0.0), number("duration", 0.0)]),
        was(Op::FrameRange, "frame-range", vec![video], vec![video], vec![number("start_frame", 0.0), number("length", 16.0)]),
        was(Op::ConcatAudio, "concat-audio", vec![slot_of("音频1", A), slot_of("音频2", A)], vec![audio], vec![choice("direction", "后面")]),
        was(Op::MergeAudio, "merge-audio", vec![slot_of("音频1", A), slot_of("音频2", A)], vec![audio], vec![choice("merge_method", "相加")]),
        was(Op::MixAudio, "mix-audio", TRACKS.map(|t| opt(t, A)).to_vec(), vec![audio], LEVELS.iter().map(|k| number(k, 0.0)).chain([choice("length", "最长的"), toggle("again", false)]).collect()),
        was(Op::ChangeSpeed, "change-speed", vec![audio], vec![audio], vec![number("speed", 1.0), toggle("keep_pitch", true)]),
        was(Op::ShiftPitch, "shift-pitch", vec![audio], vec![audio], vec![number("half_tones", 0.0)]),
        was(Op::CsvPick, "csv-pick", vec![slot_of("文件", F)], vec![words, slot_of("数值", N)], vec![text("column"), choice("head", "有表头"), number("from", 1.0), number("count", 0.0)]),
    ]);
}

/// Copies a value an option of before had to the one that has it now.
fn moved(from: &Params, to: &mut Params, keys: &[(&str, &str)]) {
    for (then, now) in keys {
        if let Some(v) = from.get(*then) {
            to.insert((*now).into(), v.clone());
        }
    }
}

fn said(p: &Params, key: &str) -> String {
    p.get(key).map(crate::form::num_text).unwrap_or_default()
}

fn num(p: &Params, key: &str, own: f64) -> f64 {
    p.get(key).and_then(Value::as_f64).unwrap_or(own)
}

/// A node under another, in the first place that is free: they run and are read in that order.
fn under(g: &mut Graph, id: u64, op: Op) -> u64 {
    const GAP: f32 = 40.0;
    let new = beside(g, id, op, (0.0, 0.0));
    let rects: Vec<Rect> = g.nodes.iter().filter(|n| n.id != new && g.node(new).is_some_and(|m| m.pack == n.pack)).filter_map(|n| g.item_rect(n.id)).collect();
    if let Some(mut r) = g.item_rect(new) {
        while let Some(o) = rects.iter().find(|o| r.x < o.x + o.w && o.x < r.x + r.w && r.y < o.y + o.h && o.y < r.y + r.h) {
            r.y = o.y + o.h + GAP;
        }
        if let Some(n) = g.node_mut(new) {
            n.y = r.y;
        }
    }
    new
}

pub(super) fn renew(g: &mut Graph) {
    saves(g);
    videos(g);
    sounds(g);
    // ---- the first row under the head is 0 now
    for id in of(g, Op::CsvPick) {
        let from = source(g, id, "from");
        turn(g, id, Op::TableColumn, &[("from", ""), ("head", "")], &[], |p, n| {
            n.extend([("header".into(), json!(said(p, "head") != "没有表头")), ("start".into(), json!((num(p, "from", 1.0) - 1.0).max(0.0)))]);
        });
        if let Some(f) = from {
            let less = under(g, id, Op::Math);
            set(g, less, &[("op", json!("A − B")), ("b", json!(1.0))]);
            wire(g, f, less, "a");
            wire(g, (less, 0), id, "start");
        }
    }
}

/// Whether a node gives one text and no list of them, as far as its kind tells: a written one, a model's answer to one.
fn one_text(g: &Graph, id: u64) -> bool {
    let feeds = || g.wires.iter().filter(|w| w.to == id).map(|w| w.from);
    g.node(id).is_some_and(|n| match n.op {
        Op::Text => !n.flag("split") && feeds().all(|f| one_text(g, f)),
        Op::TextGen => feeds().all(|f| one_text(g, f)),
        Op::LoadTe | Op::LoadVideo | Op::LoadAudio => true,
        Op::LoadImage => !n.input_file().to_lowercase().ends_with(".pdf"),
        _ => false,
    })
}

/// The one node that saves, in place of eight. A prefix left empty was `Korat` for the first and for files, and goes by the kind now.
fn saves(g: &mut Graph) {
    let named = |n: &mut Params| {
        if said(n, "prefix").trim().is_empty() {
            n.insert("prefix".into(), json!("Korat"));
        }
    };
    for id in of(g, Op::Save) {
        // (a node a kind: they run in the order they lie, and number their files in it)
        let (texts, kinds) = (source(g, id, "文本"), ["图像", "视频", "文本"].map(|i| source(g, id, i)));
        let prefix = source(g, id, "prefix");
        turn(g, id, Op::SaveAny, &[("图像", ""), ("视频", ""), ("文本", "")], &[], |_, n| named(n));
        let mut own = Some(id);
        for from in kinds.into_iter().flatten() {
            let to = own.take().unwrap_or_else(|| {
                let new = under(g, id, Op::SaveAny);
                let same = g.node(id).map(|n| n.params.clone()).unwrap_or_default();
                if let Some(n) = g.node_mut(new) {
                    n.params = same;
                }
                if let Some(p) = prefix {
                    wire(g, p, new, "prefix");
                }
                new
            });
            // (all texts were one file, a line each)
            let from = if Some(from) == texts && !one_text(g, from.0) {
                let join = under(g, to, Op::TextConcat);
                set(g, join, &[("whole", json!(true)), ("delimiter", json!("\n"))]);
                wire(g, from, join, "string_a");
                (join, 0)
            } else {
                from
            };
            wire(g, from, to, "输入");
        }
    }
    for id in of(g, Op::SaveText) {
        // (what went on from it goes on from what came in)
        let (from, to) = (source(g, id, "文本"), goes_to(g, id, 0));
        turn(g, id, Op::SaveAny, &[("文本", "输入"), ("format", "text_format")], &[(0, usize::MAX)], |p, n| {
            moved(p, n, &[("format", "text_format")]);
            named(n);
        });
        if let Some((f, o)) = from {
            for (n, p) in to {
                let _ = g.connect(f, o, n, p);
            }
        }
    }
    for id in of(g, Op::SaveAnimated) {
        let lossless = source(g, id, "lossless").is_none() && g.node(id).is_some_and(|n| n.flag("lossless"));
        let quality = if lossless { "" } else { "webp_quality" };
        turn(g, id, Op::SaveAny, &[("图像", "输入"), ("quality", quality), ("format", ""), ("lossless", ""), ("webp_method", ""), ("compress_level", "")], &[], |p, n| {
            // (at 100 it is without loss: what lost a little at 100 is at 99)
            let q = if lossless { 100.0 } else { num(p, "quality", 80.0).min(99.0) };
            n.extend([("image_format".into(), json!(if said(p, "format") == "png" { "apng" } else { "webp 动图" })), ("webp_quality".into(), json!(q))]);
            named(n);
        });
    }
    for id in of(g, Op::SaveFolder) {
        let (folder, name) = (source(g, id, "folder_name"), source(g, id, "filename_prefix"));
        let mut parts = [String::new(), String::new()];
        turn(g, id, Op::SaveAny, &[("图像", "输入"), ("文本", "caption"), ("folder_name", ""), ("filename_prefix", ""), ("mode", "")], &[], |p, n| {
            let or = |key: &str, own: &str| Some(said(p, key)).filter(|s| !s.trim().is_empty()).unwrap_or_else(|| own.to_owned());
            parts = [or("folder_name", "dataset"), or("filename_prefix", "image")];
            n.extend([("prefix".into(), json!(parts.join("/"))), ("exists".into(), json!(if said(p, "mode") == "递增" { "自动编号" } else { "覆盖" }))]);
        });
        if folder.is_some() || name.is_some() {
            let path = under(g, id, Op::Text);
            let written = |wired: bool, mark: &str, own: &str| if wired { mark.to_owned() } else { own.to_owned() };
            set(g, path, &[("text", json!(format!("{}/{}", written(folder.is_some(), "{1}", &parts[0]), written(name.is_some(), "{2}", &parts[1]))))]);
            for (from, to) in [(folder, "文本1"), (name, "文本2")] {
                if let Some(f) = from {
                    wire(g, f, path, to);
                }
            }
            wire(g, (path, 0), id, "prefix");
        }
    }
    for id in of(g, Op::SaveAudio) {
        turn(g, id, Op::SaveAny, &[("音频", "输入"), ("format", "audio_format")], &[], |p, n| moved(p, n, &[("format", "audio_format")]));
    }
    for id in of(g, Op::SaveVideo) {
        let codec = match g.node(id).map(|n| n.text("container")).as_deref() {
            Some("webm") => "webm_codec",
            Some("mkv") => "mkv_codec",
            Some("mov") => "mov_codec",
            _ => "mp4_codec",
        };
        turn(g, id, Op::SaveAny, &[("视频", "输入"), ("container", "video_format"), ("codec", codec)], &[], |p, n| {
            moved(p, n, &[("container", "video_format")]);
            // (one the container does not take was refused: what it takes by itself)
            let takes = def(Op::SaveAny).widgets.iter().any(|w| matches!(w, W::Combo { key, src: Src::Fixed(of), .. } if *key == codec && of.contains(&&*said(p, "codec"))));
            if takes {
                n.insert(codec.into(), json!(said(p, "codec")));
            }
        });
    }
    for id in of(g, Op::SaveMesh) {
        turn(g, id, Op::SaveAny, &[("3D 模型", "输入"), ("format", "mesh_format")], &[], |p, n| moved(p, n, &[("format", "mesh_format")]));
    }
    for id in of(g, Op::SaveFile) {
        turn(g, id, Op::SaveAny, &[("文件", "输入")], &[], |_, n| named(n));
    }
}

fn videos(g: &mut Graph) {
    for id in of(g, Op::VideoFrames) {
        turn(g, id, Op::VideoSplit, &[("max", "most")], &[(0, 0)], |p, n| moved(p, n, &[("max", "most")]));
    }
    for id in of(g, Op::VideoParts) {
        turn(g, id, Op::VideoSplit, &[], &[], |_, _| {});
    }
    // ---- a video of some frames of a video: taken apart, and made again at its own rate
    for id in of(g, Op::SampleFrames) {
        let (film, way) = (source(g, id, "视频"), g.node(id).map(|n| n.text("strategy")).unwrap_or_default());
        let count = source(g, id, "num_frames");
        let seed = source(g, id, "seed");
        let p = g.node(id).map(|n| n.params.clone()).unwrap_or_default();
        let many = num(&p, "num_frames", 16.0);
        let split = under(g, id, Op::VideoSplit);
        turn(g, id, Op::CreateVideo, &[("视频", ""), ("num_frames", ""), ("strategy", ""), ("seed", "")], &[], |_, _| {});
        let rate = match way.as_str() {
            "开头" => {
                set(g, split, &[("most", json!(many))]);
                split
            }
            "结尾" => {
                set(g, split, &[("start", json!(-many)), ("most", json!(many))]);
                split
            }
            way => {
                set(g, split, &[("pick", json!(if way == "随机" { "随机" } else { "均匀" })), ("count", json!(many)), ("seed", json!(num(&p, "seed", 0.0)))]);
                // (whose rate is that of the frames taken: the film's own is a whole one's)
                let own = under(g, id, Op::VideoSplit);
                set(g, own, &[("most", json!(1.0))]);
                own
            }
        };
        let film_to = if rate == split { vec![split] } else { vec![split, rate] };
        for to in film_to {
            if let Some(f) = film {
                wire(g, f, to, "视频");
            }
        }
        if let Some(f) = count {
            wire(g, f, split, if rate == split { "most" } else { "count" });
            if way == "结尾" {
                let less = under(g, id, Op::Math);
                set(g, less, &[("op", json!("A × B")), ("b", json!(-1.0))]);
                wire(g, f, less, "a");
                wire(g, (less, 0), split, "start");
            }
        }
        if let Some(f) = seed.filter(|_| way == "随机") {
            wire(g, f, split, "seed");
        }
        wire(g, (split, 0), id, "图像");
        wire(g, (rate, 2), id, "fps");
    }
    for id in of(g, Op::TrimVideo) {
        turn(g, id, Op::VideoTrim, &[("start_time", "start")], &[], |p, n| moved(p, n, &[("start_time", "start")]));
    }
    for id in of(g, Op::FrameRange) {
        turn(g, id, Op::VideoTrim, &[("length", "frames")], &[], |p, n| {
            moved(p, n, &[("length", "frames")]);
            n.insert("unit".into(), json!("帧"));
        });
    }
}

fn sounds(g: &mut Graph) {
    for id in of(g, Op::ConcatAudio) {
        let before = g.node(id).is_some_and(|n| n.text("direction") == "前面");
        let ins: &[(&str, &str)] = if before { &[("音频1", "音频2"), ("音频2", "音频1"), ("direction", "")] } else { &[("direction", "")] };
        turn(g, id, Op::AudioConcat, ins, &[], |_, _| {});
    }
    // ---- as long as the first, and scaled down as a whole where it was too loud
    for id in of(g, Op::MergeAudio) {
        turn(g, id, Op::AudioMix, &[("merge_method", "method")], &[], |p, n| {
            moved(p, n, &[("merge_method", "method")]);
            n.extend([("length".into(), json!("第一段")), ("peaks".into(), json!("归一化"))]);
        });
    }
    for id in of(g, Op::MixAudio) {
        turn(g, id, Op::AudioMix, &[], &[], |p, n| {
            n.insert("length".into(), json!(if said(p, "length") == "第一段" { "第一段" } else { "最长" }));
        });
    }
    for op in [Op::ChangeSpeed, Op::ShiftPitch] {
        for id in of(g, op) {
            turn(g, id, Op::AudioSpeed, &[], &[], |_, _| {});
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::tests::demo_app;
    use crate::graph::{App, Data, Px};

    /// A graph with an old node, what `ins` say wired into its inputs (by what they go by), its values, and what takes its outputs: renewed.
    /// Gives the graph, the old node's id, the sources' in order, and those of the takers.
    fn old(op: Op, ins: &[(&str, Op, usize)], values: &[(&str, Value)], outs: &[usize]) -> (Graph, u64, Vec<u64>, Vec<u64>) {
        let mut g = Graph::default();
        let n = g.add(op, 600.0, 100.0);
        g.node_mut(n).unwrap().title = "mine".into();
        set(&mut g, n, values);
        let from: Vec<u64> = ins
            .iter()
            .map(|(input, op, out)| {
                let f = g.add(*op, 0.0, 300.0);
                let port = input_at(g.node(n).unwrap().op, input).unwrap_or_else(|| panic!("no input {input}"));
                g.connect(f, *out, n, port).unwrap();
                f
            })
            .collect();
        let to: Vec<u64> = outs
            .iter()
            .map(|o| {
                let t = g.add(Op::Preview, 1200.0, 100.0);
                g.connect(n, *o, t, 0).unwrap();
                t
            })
            .collect();
        super::super::renew(&mut g);
        assert_eq!(g.node(n).unwrap().title, "mine");
        assert!(g.nodes.iter().all(|n| !def(n.op).title.is_empty()), "{op:?}: one of before is left");
        // (nothing lies on another; and once more nothing happens)
        let rects: Vec<_> = g.nodes.iter().filter(|m| m.x == 600.0).filter_map(|m| g.item_rect(m.id)).collect();
        assert!(rects.iter().enumerate().all(|(i, a)| rects[..i].iter().all(|b| !a.intersects(b))), "{op:?}: {rects:?}");
        let again = |g: &Graph| (g.nodes.iter().map(|n| (n.id, n.op, n.params.clone())).collect::<Vec<_>>(), g.wires.clone());
        let was = again(&g);
        super::super::renew(&mut g);
        assert!(again(&g) == was, "{op:?} is renewed for ever");
        (g, n, from, to)
    }

    /// The values a node has of these.
    fn has(g: &Graph, id: u64, values: &[(&str, Value)]) {
        let n = g.node(id).unwrap();
        for (k, v) in values {
            assert_eq!(n.params.get(*k), Some(v), "{k}");
        }
    }

    #[test]
    fn what_saved_saves_the_same() {
        // ---- the first one: a node a kind, and all texts in one file
        let (g, n, f, _) = old(Op::Save, &[("图像", Op::LoadImage, 0), ("视频", Op::LoadVideo, 0), ("文本", Op::Seed, 0)], &[("prefix", json!(" "))], &[]);
        let saves = of(&g, Op::SaveAny);
        assert_eq!((saves.len(), saves[0], source(&g, n, "输入"), source(&g, saves[1], "输入")), (3, n, Some((f[0], 0)), Some((f[1], 0))));
        assert!(saves.windows(2).all(|w| g.node(w[0]).unwrap().y < g.node(w[1]).unwrap().y), "in the order they ran in");
        saves.iter().for_each(|s| has(&g, *s, &[("prefix", json!("Korat"))]));
        let (join, _) = source(&g, saves[2], "输入").unwrap();
        assert!(g.wires.iter().any(|w| w.from == f[2] && w.to == join), "through what makes one text of them");
        let (g, n, f, _) = old(Op::Save, &[("视频", Op::LoadVideo, 0), ("prefix", Op::Seed, 0)], &[], &[]);
        assert_eq!((g.nodes.len(), source(&g, n, "输入"), source(&g, n, "prefix")), (3, Some((f[0], 0)), Some((f[1], 0))));
        // (a text that is written is one: nothing between)
        let (g, n, f, _) = old(Op::Save, &[("文本", Op::Text, 0)], &[], &[]);
        assert_eq!((g.nodes.len(), source(&g, n, "输入")), (2, Some((f[0], 0))));
        let (g, n, ..) = old(Op::Save, &[], &[("prefix", json!("a/b"))], &[]);
        has(&g, n, &[("prefix", json!("a/b"))]);
        // ---- text: what went on from it goes on from where it came
        let (g, n, f, to) = old(Op::SaveText, &[("文本", Op::Seed, 0)], &[("format", json!("json"))], &[0]);
        assert_eq!((g.node(n).unwrap().op, source(&g, n, "输入"), g.input_of(to[0], 0)), (Op::SaveAny, Some((f[0], 0)), Some((f[0], 0))));
        has(&g, n, &[("text_format", json!("json"))]);
        // ---- pictures that move
        let (g, n, f, _) = old(Op::SaveAnimated, &[("图像", Op::LoadImage, 0), ("fps", Op::Seed, 0)], &[("format", json!("webp")), ("lossless", json!(true)), ("quality", json!(70)), ("fps", json!(12.5))], &[]);
        has(&g, n, &[("image_format", json!("webp 动图")), ("webp_quality", json!(100.0)), ("fps", json!(12.5))]);
        assert_eq!((source(&g, n, "输入"), source(&g, n, "fps")), (Some((f[0], 0)), Some((f[1], 0))));
        for (format, quality, now, q) in [("webp", 100.0, "webp 动图", 99.0), ("webp", 35.0, "webp 动图", 35.0), ("png", 80.0, "apng", 80.0)] {
            let (g, n, f, _) = old(Op::SaveAnimated, &[("quality", Op::Seed, 0)], &[("format", json!(format)), ("lossless", json!(false)), ("quality", json!(quality))], &[]);
            has(&g, n, &[("image_format", json!(now)), ("webp_quality", json!(q))]);
            assert_eq!(source(&g, n, "webp_quality"), Some((f[0], 0)));
        }
        // ---- a folder and a name are one prefix
        let (g, n, f, _) = old(Op::SaveFolder, &[("图像", Op::LoadImage, 0), ("文本", Op::Seed, 0)], &[("folder_name", json!("set")), ("filename_prefix", json!(""))], &[]);
        has(&g, n, &[("prefix", json!("set/image")), ("exists", json!("覆盖"))]);
        assert_eq!((g.nodes.len(), source(&g, n, "caption")), (3, Some((f[1], 0))));
        let (g, n, ..) = old(Op::SaveFolder, &[("filename_prefix", Op::Seed, 0)], &[("folder_name", json!("set")), ("mode", json!("递增"))], &[]);
        has(&g, n, &[("exists", json!("自动编号"))]);
        assert!(g.nodes.len() == 3 && source(&g, n, "prefix").is_some());
        // ---- sounds, videos, models, files
        let (g, n, f, _) = old(Op::SaveAudio, &[("音频", Op::LoadAudio, 0)], &[("format", json!("opus")), ("opus_quality", json!("64k")), ("prefix", json!(""))], &[]);
        has(&g, n, &[("audio_format", json!("opus")), ("opus_quality", json!("64k")), ("prefix", json!(""))]);
        assert_eq!(source(&g, n, "输入"), Some((f[0], 0)));
        for (container, codec, key, now) in [("webm", "av1", "webm_codec", "av1"), ("mkv", "prores", "mkv_codec", "prores"), ("mov", "自动", "mov_codec", "自动"), ("mp4", "vp9", "mp4_codec", "自动")] {
            let (g, n, f, _) = old(Op::SaveVideo, &[("视频", Op::LoadVideo, 0)], &[("container", json!(container)), ("codec", json!(codec)), ("crf", json!(27.0))], &[]);
            has(&g, n, &[("video_format", json!(container)), (key, json!(now)), ("crf", json!(27.0))]);
            assert_eq!(source(&g, n, "输入"), Some((f[0], 0)));
        }
        let (g, n, f, _) = old(Op::SaveMesh, &[("3D 模型", Op::LoadMesh, 0)], &[("format", json!("stl"))], &[]);
        has(&g, n, &[("mesh_format", json!("stl")), ("prefix", json!("Korat"))]);
        assert_eq!(source(&g, n, "输入"), Some((f[0], 0)));
        // (a sound went into it as a file: it is a sound, and copied as it was)
        let (g, n, f, _) = old(Op::SaveFile, &[("文件", Op::LoadAudio, 0)], &[("prefix", json!(""))], &[]);
        has(&g, n, &[("prefix", json!("Korat")), ("audio_format", json!("原格式"))]);
        assert_eq!(source(&g, n, "输入"), Some((f[0], 0)));
    }

    #[test]
    fn videos_and_sounds_of_before() {
        let one = |g: &Graph, id: u64, op: Op, input: &str, from: u64| assert_eq!((g.node(id).unwrap().op, source(g, id, input)), (op, Some((from, 0))));
        let (g, n, f, to) = old(Op::VideoFrames, &[("视频", Op::LoadVideo, 0), ("max", Op::Seed, 0)], &[("start", json!(-3.0)), ("every", json!(2.0)), ("max", json!(5.0))], &[0]);
        one(&g, n, Op::VideoSplit, "视频", f[0]);
        one(&g, n, Op::VideoSplit, "most", f[1]);
        has(&g, n, &[("pick", json!("按间隔")), ("start", json!(-3.0)), ("every", json!(2.0)), ("most", json!(5.0))]);
        assert_eq!(g.input_of(to[0], 0), Some((n, 0)));
        let (g, n, f, to) = old(Op::VideoParts, &[("视频", Op::LoadVideo, 0)], &[], &[0, 1, 2]);
        one(&g, n, Op::VideoSplit, "视频", f[0]);
        has(&g, n, &[("start", json!(0.0)), ("every", json!(1.0)), ("most", json!(0.0))]);
        assert_eq!([0, 1, 2].map(|k| g.input_of(to[k], 0)), [0, 1, 2].map(|k| Some((n, k))));
        // ---- a video of some of its frames, at its own rate
        for (way, values, own_rate) in [
            ("均匀", vec![("pick", json!("均匀")), ("count", json!(6.0))], true),
            ("随机", vec![("pick", json!("随机")), ("count", json!(6.0)), ("seed", json!(9.0))], true),
            ("开头", vec![("pick", json!("按间隔")), ("start", json!(0.0)), ("every", json!(1.0)), ("most", json!(6.0))], false),
            ("结尾", vec![("pick", json!("按间隔")), ("start", json!(-6.0)), ("every", json!(1.0)), ("most", json!(6.0))], false),
        ] {
            let (g, n, f, to) = old(Op::SampleFrames, &[("视频", Op::LoadVideo, 0)], &[("num_frames", json!(6.0)), ("strategy", json!(way)), ("seed", json!(9.0))], &[0]);
            assert_eq!((g.node(n).unwrap().op, g.input_of(to[0], 0)), (Op::CreateVideo, Some((n, 0))));
            let ((split, 0), (rate, 2)) = (source(&g, n, "图像").unwrap(), source(&g, n, "fps").unwrap()) else { panic!("{way}") };
            one(&g, split, Op::VideoSplit, "视频", f[0]);
            one(&g, rate, Op::VideoSplit, "视频", f[0]);
            has(&g, split, &values);
            assert_eq!(rate != split, own_rate, "{way}");
            if own_rate {
                has(&g, rate, &[("most", json!(1.0)), ("every", json!(1.0))]);
            }
        }
        let (g, n, f, _) = old(Op::SampleFrames, &[("num_frames", Op::Seed, 0)], &[("strategy", json!("结尾"))], &[]);
        let (split, _) = source(&g, n, "图像").unwrap();
        assert!(source(&g, split, "most") == Some((f[0], 0)) && source(&g, split, "start").is_some_and(|s| s.0 != f[0]), "as many from the end");
        let (g, n, f, _) = old(Op::TrimVideo, &[("视频", Op::LoadVideo, 0), ("start_time", Op::Seed, 0)], &[("start_time", json!(-2.5)), ("duration", json!(1.25))], &[]);
        one(&g, n, Op::VideoTrim, "视频", f[0]);
        one(&g, n, Op::VideoTrim, "start", f[1]);
        has(&g, n, &[("unit", json!("秒")), ("start", json!(-2.5)), ("duration", json!(1.25))]);
        let (g, n, f, _) = old(Op::FrameRange, &[("视频", Op::LoadVideo, 0), ("length", Op::Seed, 0)], &[("start_frame", json!(7.0)), ("length", json!(3.0))], &[]);
        one(&g, n, Op::VideoTrim, "frames", f[1]);
        has(&g, n, &[("unit", json!("帧")), ("start_frame", json!(7.0)), ("frames", json!(3.0))]);
        // ---- sounds
        for (way, first) in [("后面", 0), ("前面", 1)] {
            let (g, n, f, _) = old(Op::ConcatAudio, &[("音频1", Op::LoadAudio, 0), ("音频2", Op::EmptyAudio, 0)], &[("direction", json!(way))], &[]);
            one(&g, n, Op::AudioConcat, "音频1", f[first]);
            one(&g, n, Op::AudioConcat, "音频2", f[1 - first]);
        }
        let (g, n, f, _) = old(Op::MergeAudio, &[("音频1", Op::LoadAudio, 0), ("音频2", Op::EmptyAudio, 0)], &[("merge_method", json!("相减"))], &[]);
        one(&g, n, Op::AudioMix, "音频2", f[1]);
        has(&g, n, &[("method", json!("相减")), ("length", json!("第一段")), ("peaks", json!("归一化")), ("db_2", json!(0.0))]);
        for (then, now) in [("最长的", "最长"), ("第一段", "第一段")] {
            let (g, n, f, _) = old(Op::MixAudio, &[("音频1", Op::LoadAudio, 0), ("音频3", Op::EmptyAudio, 0), ("db_3", Op::Seed, 0)], &[("length", json!(then)), ("again", json!(true)), ("db_3", json!(-9.0))], &[]);
            one(&g, n, Op::AudioMix, "音频3", f[1]);
            one(&g, n, Op::AudioMix, "db_3", f[2]);
            has(&g, n, &[("method", json!("相加")), ("length", json!(now)), ("again", json!(true)), ("peaks", json!("限幅")), ("db_3", json!(-9.0))]);
        }
        let (g, n, f, _) = old(Op::ChangeSpeed, &[("音频", Op::LoadAudio, 0)], &[("speed", json!(1.5)), ("keep_pitch", json!(false))], &[]);
        one(&g, n, Op::AudioSpeed, "音频", f[0]);
        has(&g, n, &[("speed", json!(1.5)), ("keep_pitch", json!(false)), ("half_tones", json!(0.0))]);
        let (g, n, ..) = old(Op::ShiftPitch, &[("half_tones", Op::Seed, 0)], &[("half_tones", json!(5.0))], &[]);
        has(&g, n, &[("speed", json!(1.0)), ("half_tones", json!(5.0))]);
        // ---- a column: the first row under the head was 1
        let (g, n, f, to) = old(Op::CsvPick, &[("文件", Op::LoadFile, 0)], &[("column", json!("b")), ("head", json!("没有表头")), ("from", json!(4.0)), ("count", json!(2.0))], &[0, 1]);
        one(&g, n, Op::TableColumn, "文件", f[0]);
        has(&g, n, &[("column", json!("b")), ("header", json!(false)), ("start", json!(3.0)), ("count", json!(2.0))]);
        assert_eq!([0, 1].map(|k| g.input_of(to[k], 0)), [Some((n, 0)), Some((n, 1))]);
        let (g, n, f, _) = old(Op::CsvPick, &[("from", Op::Seed, 0)], &[], &[]);
        assert!(source(&g, n, "start").is_some_and(|s| s.0 != f[0]), "one less than the number that comes");
        has(&g, n, &[("header", json!(true))]);
        // ---- words of options, and the wires of one whose options stand in another order
        let mut g = Graph::default();
        for (op, key, then, now) in [(Op::FadeAudio, "curve", json!("直线"), "线性"), (Op::FadeAudio, "curve", json!("平滑"), "等功率"), (Op::Spectrogram, "axis", json!("均匀"), "线性"), (Op::EmptyAudio, "channels", json!(1.0), "单声道"), (Op::EmptyAudio, "channels", json!(2), "立体声")] {
            let n = g.add(op, 0.0, 0.0);
            set(&mut g, n, &[(key, then)]);
            super::super::renew(&mut g);
            has(&g, n, &[(key, json!(now))]);
        }
        for (op, ids) in THEN {
            assert!(ids.iter().all(|k| input_at(*op, k).is_some()) && ids.len() == def(*op).inputs.len(), "{op:?}");
        }
    }

    /// Workflows of before run: the files they save are the same, by name and to the byte, as the old nodes wrote them.
    #[test]
    fn what_they_saved_is_the_same_to_the_byte() {
        let mut app = demo_app();
        let pictures: Vec<Px> = (0..3u32).map(|i| Px::rgba(::image::RgbaImage::from_fn(20 + i, 10, |x, y| ::image::Rgba([(x * 9) as u8, (y * 20) as u8, (i * 70) as u8, 200])))).collect();
        let run = |app: &mut App, nodes: &[(Op, &[(&str, Value)], &str, Data)]| {
            let _ = std::fs::remove_dir_all(app.outputs_dir());
            for (op, values, input, what) in nodes {
                app.graph = Graph::new(app.graph.tab, app.graph.instance);
                let g = &mut app.graph;
                let (n, from) = (g.add(*op, 400.0, 0.0), g.add(if matches!(what, Data::Image(_)) { Op::LoadImage } else { Op::Boolean }, 0.0, 0.0));
                set(g, n, values);
                g.connect(from, 0, n, input_at(*op, input).unwrap()).unwrap();
                super::super::renew(&mut app.graph);
                // (what is wired: put there as if it had been made)
                let order: Vec<u64> = app.graph.order(None).into_iter().filter(|x| *x != from).collect();
                app.graph.node_mut(from).unwrap().outs = vec![Some(what.clone()), None];
                assert!(!order.is_empty());
                for id in order {
                    let ins: Vec<Option<Data>> = def(app.graph.node(id).unwrap().op).inputs.iter().enumerate().map(|(p, s)| app.graph.input_of(id, p).and_then(|(f, o)| app.graph.node(f)?.outs.get(o)?.clone()).and_then(|d| { let t = d.ty(); d.convert(s.as_which(t)) })).collect();
                    let dirs = crate::graph::local::Dirs { outputs: app.outputs_dir(), temp: app.temp_dir(), inputs: app.inputs_dir(), origin: None };
                    let node = app.graph.node(id).unwrap();
                    let made = crate::graph::local::run_node(def(node.op), &node.params, &ins, Default::default(), &dirs).unwrap();
                    app.graph.node_mut(id).unwrap().outs = made.outs;
                }
            }
            let mut v = Vec::new();
            let mut stack = vec![app.outputs_dir()];
            while let Some(d) = stack.pop() {
                for e in std::fs::read_dir(d).unwrap().flatten() {
                    if e.path().is_dir() { stack.push(e.path()) } else { v.push((e.path().strip_prefix(app.outputs_dir()).unwrap().to_string_lossy().into_owned(), std::fs::read(e.path()).unwrap())) }
                }
            }
            v.sort();
            v
        };
        let png = |p: &Px| crate::imgops::png_rgba(p.w, p.h, &p.px);
        let all = Data::Image(pictures.clone());
        let words = Data::Text(vec!["one".into(), "two\n".into()]);
        let got = run(&mut app, &[(Op::Save, &[("prefix", json!("人像/k"))], "图像", all.clone()), (Op::Save, &[("prefix", json!("t"))], "文本", words.clone()), (Op::SaveText, &[("prefix", json!("s")), ("format", json!("md"))], "文本", words)]);
        let want: Vec<(String, Vec<u8>)> = (0..3).map(|i| (format!("人像/k_{:05}_.png", i + 1), png(&pictures[i]))).collect();
        let texts = [("s_00001_.md", "one"), ("s_00002_.md", "two\n"), ("t_00001_.txt", "one\ntwo\n")].map(|(n, t)| (n.to_owned(), t.as_bytes().to_vec()));
        let mut want: Vec<_> = want.into_iter().chain(texts).collect();
        want.sort();
        assert_eq!(got.iter().map(|f| &f.0).collect::<Vec<_>>(), want.iter().map(|f| &f.0).collect::<Vec<_>>());
        assert!(got == want);
        // (a training set's folder: its names from 0, and its pictures' pixels)
        let got = run(&mut app, &[(Op::SaveFolder, &[("folder_name", json!("set")), ("filename_prefix", json!("p"))], "图像", all)]);
        assert_eq!(got.iter().map(|f| f.0.as_str()).collect::<Vec<_>>(), ["set/p_00000.png", "set/p_00001.png", "set/p_00002.png"]);
        assert!(got.iter().zip(&pictures).all(|(f, p)| ::image::load_from_memory(&f.1).unwrap().to_rgba8() == p.to_rgba()));
        let _ = std::fs::remove_dir_all(&app.data_dir);
    }
}
