//! Text Encode, VAE Encode and VAE Decode were one node each, whatever was made with them (up to 12-26): now there is one for images, one for videos and one for
//! sounds, each with inputs of its own that never change; for videos every model has a Text Encode of its own. Which of them a file's node is goes by the family it
//! was for, else by what only a video has. What one image model alone took (MOSS-Image's maps, Krea 2's reference mask) is a node behind the encoder. (Nothing changes where the library in use still has the
//! one node.)

use super::*;

/// Inputs that are called something else there: (the node, then, now).
pub(super) const INPUTS: &[(Op, &str, &str)] = &[(Op::VaeEncodeVideo, "image", "video"), (Op::VaeDecodeAudio, "vae", "audio_vae")];

/// What only an encoder for videos reads.
pub(super) const FILM: [&str; 10] = ["first_image", "last_image", "video", "video_1", "video_2", "video_3", "audio", "audio_1", "audio_2", "audio_3"];

fn makes_video(family: &str) -> bool {
    library::active().families[family]["makes"] == "video"
}

/// The node of now, where the library has it.
fn or(now: Op, then: Op) -> Op {
    if op_of(now.0).is_some() { now } else { then }
}

/// The text encode for a family.
pub fn encoder(family: &str) -> Op {
    match family {
        "h3v" => or(Op::TextH3, Op::Encode),
        "ltx25" => or(Op::TextLtx, Op::Encode),
        _ => Op::Encode,
    }
}

/// Whether it is a video model's own.
fn films(op: Op) -> bool {
    matches!(op, Op::TextH3 | Op::TextLtx)
}

/// The VAE decode for a family.
pub fn decoder(family: &str) -> Op {
    if makes_video(family) { or(Op::VaeDecodeVideo, Op::VaeDecode) } else { Op::VaeDecode }
}

/// Which node one of a file is now. `takes`, `gives`: whether its input or output of this name has a wire.
pub fn now(op: Op, family: &str, takes: &dyn Fn(&str) -> bool, gives: &dyn Fn(&str) -> bool) -> Op {
    let video = |of: &[&str]| if family.is_empty() { of.iter().any(|k| takes(k)) } else { makes_video(family) };
    match op {
        // (whose it is, where the file does not say: `settle` looks at its sampler's model)
        Op::Encode if family.is_empty() && takes("video") => encoder("ltx25"),
        Op::Encode if family.is_empty() && video(&FILM) => encoder("h3v"),
        Op::Encode => encoder(family),
        Op::VaeEncode if video(&["audio"]) => or(Op::VaeEncodeVideo, op),
        Op::VaeDecode if gives("audio") && !gives("video") => or(Op::VaeDecodeAudio, op),
        Op::VaeDecode if video(&["audio_vae"]) || gives("video") || gives("exr") => or(Op::VaeDecodeVideo, op),
        op => op,
    }
}

/// Those of `g` that say nothing of what they are for become the ones for videos where a sampler with a model for those is wired to them, or, wired to no sampler
/// yet, where all of the models there make videos; a text encode becomes that model's own. `family`: that of a model file. `ids`: what was one node for all.
pub fn settle(g: &mut Graph, ids: &dyn Fn(u64) -> bool, family: &dyn Fn(&str) -> String) {
    let ids: Vec<u64> = g.nodes.iter().filter(|n| matches!(n.op, Op::Encode | Op::VaeEncode | Op::VaeDecode) || films(n.op) && ids(n.id)).map(|n| n.id).collect();
    let there: Vec<String> = g.nodes.iter().filter(|n| n.op == Op::LoadModel).map(|n| n.text("dit")).filter(|d| !d.is_empty()).map(|d| family(&d)).collect();
    let all = there.first().filter(|_| there.iter().all(|f| makes_video(f))).cloned();
    for id in ids {
        let by = match sampled_by(g, id) {
            Some(dit) => Some(family(&dit)),
            None => all.clone().filter(|_| g.node(id).is_some_and(|n| n.family().is_empty())),
        };
        let Some(fam) = by.filter(|f| makes_video(f)) else { continue };
        let Some(op) = g.node(id).map(|n| if films(n.op) { encoder(&fam) } else { now(n.op, &fam, &|_| false, &|_| false) }).filter(|op| g.node(id).is_some_and(|n| n.op != *op)) else { continue };
        turn(g, id, op, &[("image", "video")], &[], |_, now| {
            now.insert(FAM_KEY.into(), json!(fam));
        });
    }
}

/// The model file of the sampler a node is wired to, over what conditions and latents go through.
fn sampled_by(g: &Graph, id: u64) -> Option<String> {
    let goes = |w: &&Wire| g.node(w.from).and_then(|n| def(n.op).outputs.get(w.out)).is_some_and(|s| matches!(s.ty, Ty::Held("conditioning" | "latent")));
    let (mut left, mut seen) = (vec![id], HashSet::from([id]));
    while let Some(at) = left.pop() {
        if g.node(at)?.op == Op::Sample {
            return source(g, at, "model").and_then(|(m, _)| g.node(m)).map(|m| m.text("dit")).filter(|d| !d.is_empty());
        }
        for w in g.wires.iter().filter(goes).filter(|w| w.from == at || w.to == at) {
            let next = if w.from == at { w.to } else { w.from };
            if seen.insert(next) {
                left.push(next);
            }
        }
    }
    None
}

/// Whether a node of a file is one of now, whose wires say all: whether its video has a sound, which picture is its first frame.
pub fn told(op: Op) -> bool {
    films(op) || matches!(op, Op::VaeDecodeVideo | Op::VaeDecodeAudio)
}

/// What the one text encode took for one model alone.
const MAPS: [&str; 3] = ["color", "depth", "ref_mask"];

/// The options of its maps, which go with them: (then, now).
pub const MAPS_SET: [(&str, &str); 3] = [("control_strength", "strength"), ("control_start", "start"), ("control_end", "end")];

/// The text encode for images as it was with those, where a file's has one wired.
pub fn with_maps(op: Op, takes: &dyn Fn(&str) -> bool) -> Op {
    if op == Op::Encode && op_of(Op::MapControl.0).is_some() && MAPS.iter().any(|k| takes(k)) { Op::EncodeWhole } else { op }
}

pub(super) fn defs(v: &mut Vec<Def>) {
    let mut inputs = vec![slot_of("te", Ty::Clip).k("te"), slot_of("vae", Ty::Vae).k("vae")];
    inputs.extend((1..=16).map(|k| { let k = library::word(&format!("image_{k}")); slot_of(k, Ty::Image).k(k) }));
    inputs.extend([slot_of("ref_mask", Ty::Mask).k("ref_mask"), slot_of("color", Ty::Image).k("color"), slot_of("depth", Ty::Image).k("depth"), slot_of("prompt", Ty::Text).k("prompt"), slot_of("negative", Ty::Text).k("negative")]);
    // (and what its options had wired)
    for (ty, keys) in [
        (Ty::Text, &["edit_format", "ref_mode", "ref_roles", "ref_position", "ref_position_before", "layout_palette", "activation"][..]),
        (Ty::Bool, &["negpip", "rewrite", "snapback", "two_characters"]),
        (Ty::Number, &["image_strength", "fidelity", "ref_boost", "ref_boost_before", "resolution", "control_strength", "control_start", "control_end"]),
    ] {
        inputs.extend(keys.iter().map(|k| slot_of(k, ty).k(k)));
    }
    v.push(was(Op::EncodeWhole, "text-encode-whole", inputs, vec![slot_of("positive", Ty::Cond), slot_of("negative", Ty::Cond)], vec![]));
}

pub(super) fn renew(g: &mut Graph) {
    for id in of(g, Op::EncodeWhole) {
        behind(g, id);
        let had = g.node(id).map(|n| n.params.clone()).unwrap_or_default();
        turn(g, id, Op::Encode, &[], &[], |_, now| now.extend(had.into_iter().filter(|(k, _)| !MAPS_SET.iter().any(|m| m.0 == k))));
    }
}

/// Puts what an encoder of before has wired of [`MAPS`] on nodes between it and what its positive condition goes to.
pub(super) fn behind(g: &mut Graph, id: u64) {
    let had = g.node(id).map(|n| n.params.clone()).unwrap_or_default();
    for (op, ins) in [(Op::MapControl, &[("color", "color"), ("depth", "depth")][..]), (Op::ReferenceMask, &[("ref_mask", "mask")])] {
        let from: Vec<((u64, usize), &str)> = ins.iter().filter_map(|(then, now)| Some((source(g, id, then)?, *now))).collect();
        if from.is_empty() || op_of(op.0).is_none() {
            continue;
        }
        let to = goes_to(g, id, 0);
        let new = beside(g, id, op, (0.0, -200.0));
        wire(g, (id, 0), new, "positive");
        for (from, input) in from {
            wire(g, from, new, input);
        }
        if op == Op::MapControl {
            set(g, new, &MAPS_SET.iter().filter_map(|(then, now)| Some((*now, had.get(*then)?.clone()))).collect::<Vec<_>>());
            for (then, now) in MAPS_SET {
                if let Some(from) = source(g, id, then) {
                    wire(g, from, new, now);
                }
            }
        }
        for (n, p) in to {
            let _ = g.connect(new, 0, n, p);
        }
        for pack in &mut g.packs {
            pack.outs.iter_mut().filter(|o| **o == (id, 0)).for_each(|o| *o = (new, 0));
        }
    }
}

/// The encoders `ids` had the first frame where the first reference is, with a model that begins with it (`first`: whether a model file does): it has its own input.
pub fn first_frames(g: &mut Graph, ids: &[u64], first: &dyn Fn(&str) -> bool) {
    for &id in ids {
        let Some(op) = g.node(id).map(|n| n.op).filter(|op| films(*op)) else { continue };
        let begins = op == Op::TextLtx || sampled_by(g, id).is_some_and(|dit| first(&dit));
        let (Some(from), Some(was), Some(now)) = (source(g, id, "image_1"), input_at(op, "image_1"), input_at(op, "first_image")) else { continue };
        if begins && g.input_of(id, now).is_none() {
            g.disconnect(id, was);
            let _ = g.connect(from.0, from.1, id, now);
        }
    }
}

/// The decoders `ids` were the one there was, which found the audio VAE by itself: they have one wired now, so that a video keeps its sound. `audio`: whether a
/// VAE file of this name is an audio VAE.
pub fn with_sound(g: &mut Graph, ids: &[u64], audio: &dyn Fn(&str) -> bool) {
    let named = |g: &Graph, id: u64, input: &str| source(g, id, input).and_then(|(l, _)| g.node(l)).filter(|n| n.op == Op::LoadVae).map(|n| n.text("vae"));
    for &id in ids {
        let Some(n) = g.node(id) else { continue };
        let (op, family) = (n.op, n.family());
        if op == Op::VaeDecodeAudio {
            // (what was wired in the one input may have been the video's)
            if named(g, id, "audio_vae").is_none_or(|f| !f.is_empty() && !audio(&f)) {
                let l = loader(g, id, "audio_vae");
                wire(g, (l, 0), id, "audio_vae");
            }
            continue;
        }
        if op != Op::VaeDecodeVideo || source(g, id, "audio_vae").is_some() || !family.is_empty() && library::active().families[&family]["audio_vae"] != true {
            continue;
        }
        // (the audio VAE was wired in the one input: the video's was found)
        if let (Some(from), true) = (source(g, id, "vae"), named(g, id, "vae").is_some_and(|f| audio(&f))) {
            let l = loader(g, id, "vae");
            wire(g, from, id, "audio_vae");
            wire(g, (l, 0), id, "vae");
            continue;
        }
        // (one that was put there for it and found no input)
        let pack = g.node(id).map_or(0, |n| n.pack);
        let loose = g.nodes.iter().find(|n| n.op == Op::LoadVae && n.pack == pack && audio(&n.text("vae")) && !g.wires.iter().any(|w| w.from == n.id)).map(|n| n.id);
        let l = loose.unwrap_or_else(|| loader(g, id, "vae"));
        wire(g, (l, 0), id, "audio_vae");
    }
}

/// A Load VAE left at Auto, below the one wired into `input` or left of the node.
fn loader(g: &mut Graph, id: u64, input: &str) -> u64 {
    match source(g, id, input).map(|f| f.0) {
        Some(l) => beside(g, l, Op::LoadVae, (0.0, 130.0)),
        None => beside(g, id, Op::LoadVae, (-340.0, 130.0)),
    }
}
