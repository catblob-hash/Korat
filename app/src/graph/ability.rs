//! What this app can do by itself, for the nodes of a library to call: `abilities.json` (the list is a promise to every backend there is, see
//! `docs/node-protocol.md`). An ability is run by its own inputs and options, whatever the node that calls it calls them.

use std::collections::HashMap;
use std::sync::OnceLock;

use serde_json::Value;

use super::Def;
use super::library::{signature, word};

/// An ability, by its name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Do(pub &'static str);

#[allow(non_upper_case_globals)]
impl Do {
    pub const LoadImage: Do = Do("io.load-image");
    pub const LoadVideo: Do = Do("io.load-video");
    pub const LoadAudio: Do = Do("io.load-audio");
    pub const LoadMesh: Do = Do("io.load-mesh");
    pub const Load3d: Do = Do("io.load-3d");
    pub const LoadFile: Do = Do("io.load-file");
    pub const LoadFolder: Do = Do("io.load-folder");
    pub const Preview: Do = Do("io.preview");
    pub const SaveAny: Do = Do("io.save");
    pub const TextBox: Do = Do("text.template");
    pub const TextJoin: Do = Do("text.join");
    pub const TextSlice: Do = Do("text.slice");
    pub const FindReplace: Do = Do("text.replace");
    pub const CompareText: Do = Do("text.compare");
    pub const RegexFind: Do = Do("text.regex");
    pub const JsonExtract: Do = Do("text.json");
    pub const TextCase: Do = Do("text.case");
    pub const TextTrim: Do = Do("text.trim");
    pub const TextLength: Do = Do("text.length");
    pub const CustomCombo: Do = Do("text.choice");
    pub const Boolean: Do = Do("logic.boolean");
    pub const Logic: Do = Do("logic.combine");
    pub const IfElse: Do = Do("logic.if");
    pub const Branch: Do = Do("logic.switch");
    pub const Number: Do = Do("number.value");
    pub const Formula: Do = Do("number.expression");
    pub const ToNumber: Do = Do("number.parse");
    pub const Seed: Do = Do("number.seed");
    pub const Resolution: Do = Do("number.resolution");
    pub const ColorPick: Do = Do("number.color");
    pub const ListMake: Do = Do("list.make");
    pub const ListSlice: Do = Do("list.slice");
    pub const ListRepeat: Do = Do("list.repeat");
    pub const ListShuffle: Do = Do("list.shuffle");
    pub const Resize: Do = Do("image.resize");
    pub const ImageCrop: Do = Do("image.crop");
    pub const RotateFlip: Do = Do("image.rotate");
    pub const ExpandCanvas: Do = Do("image.expand");
    pub const StitchImages: Do = Do("image.stitch");
    pub const Layer: Do = Do("image.composite");
    pub const TextOverlay: Do = Do("image.write");
    pub const AdjustColor: Do = Do("image.adjust");
    pub const GaussBlur: Do = Do("image.blur");
    pub const Unsharp: Do = Do("image.sharpen");
    pub const AddNoise: Do = Do("image.noise");
    pub const Quantize: Do = Do("image.quantize");
    pub const ColorTransfer: Do = Do("image.color-transfer");
    pub const Morphology: Do = Do("image.morphology");
    pub const Canny: Do = Do("image.canny");
    pub const SolidImage: Do = Do("image.solid");
    pub const ImageSize: Do = Do("image.size");
    pub const TileSplit: Do = Do("image.split-tiles");
    pub const TileMerge: Do = Do("image.merge-tiles");
    pub const Dedup: Do = Do("image.dedup");
    pub const ChannelsSplit: Do = Do("image.split-channels");
    pub const ChannelsMerge: Do = Do("image.merge-channels");
    pub const SplitAlpha: Do = Do("image.split-alpha");
    pub const JoinAlpha: Do = Do("image.join-alpha");
    pub const ColorSpace: Do = Do("image.color-space");
    pub const SdrToHdr: Do = Do("image.to-hdr");
    pub const HdrToSdr: Do = Do("image.to-sdr");
    pub const PanoView: Do = Do("image.panorama-view");
    pub const PanoJoin: Do = Do("image.panorama-join");
    pub const PanoTurn: Do = Do("image.panorama-rotate");
    pub const PictureMask: Do = Do("mask.from-image");
    pub const MaskAdjust: Do = Do("mask.adjust");
    pub const MaskCombine: Do = Do("mask.combine");
    pub const FeatherMask: Do = Do("mask.feather-edges");
    pub const SolidMask: Do = Do("mask.solid");
    pub const TrimAudio: Do = Do("audio.trim");
    pub const AudioConcat: Do = Do("audio.concat");
    pub const AudioMix: Do = Do("audio.mix");
    pub const AudioVolume: Do = Do("audio.volume");
    pub const FadeAudio: Do = Do("audio.fade");
    pub const AudioSpeed: Do = Do("audio.speed");
    pub const NormalizeLoudness: Do = Do("audio.normalize");
    pub const TrimSilence: Do = Do("audio.trim-silence");
    pub const SplitAtSilence: Do = Do("audio.split-silence");
    pub const DenoiseAudio: Do = Do("audio.denoise");
    pub const FilterAudio: Do = Do("audio.filter");
    pub const ResampleAudio: Do = Do("audio.resample");
    pub const AudioInfo: Do = Do("audio.info");
    pub const Waveform: Do = Do("audio.waveform");
    pub const Spectrogram: Do = Do("audio.spectrogram");
    pub const Equalizer: Do = Do("audio.equalize");
    pub const SplitAudio: Do = Do("audio.split-channels");
    pub const JoinAudio: Do = Do("audio.join-channels");
    pub const EmptyAudio: Do = Do("audio.empty");
    pub const VideoSplit: Do = Do("video.split");
    pub const CreateVideo: Do = Do("video.create");
    pub const VideoTrim: Do = Do("video.trim");
    pub const ConcatVideo: Do = Do("video.concat");
    pub const BurnSubtitles: Do = Do("video.burn-subtitles");
    pub const MeshInfo: Do = Do("mesh.info");
    pub const MeshPreview: Do = Do("mesh.preview");
    pub const MeshSave: Do = Do("mesh.save");
    pub const MeshToBlender: Do = Do("mesh.to-blender");
    pub const Render3d: Do = Do("mesh.render");
    pub const Render3dVideo: Do = Do("mesh.render-video");
    pub const MeshTransform: Do = Do("mesh.transform");
    pub const MeshPlace: Do = Do("mesh.place");
    pub const MeshNormalize: Do = Do("mesh.normalize");
    pub const MeshSimplify: Do = Do("mesh.simplify");
    pub const MeshSmooth: Do = Do("mesh.smooth");
    pub const MeshRepair: Do = Do("mesh.repair");
    pub const MeshNormals: Do = Do("mesh.normals");
    pub const MeshMerge: Do = Do("mesh.merge");
    pub const MeshSplit: Do = Do("mesh.split");
    pub const MeshTexture: Do = Do("mesh.set-textures");
    pub const MeshTextures: Do = Do("mesh.textures");
    pub const MeshFromHeight: Do = Do("mesh.from-height");
    pub const MeshExtrudeMask: Do = Do("mesh.extrude");
    pub const MeshPrimitive: Do = Do("mesh.primitive");
    pub const SplatConvert: Do = Do("splat.convert");
    pub const SubtitleParse: Do = Do("subtitle.parse");
    pub const SubtitleText: Do = Do("subtitle.make");
    pub const SubtitleShift: Do = Do("subtitle.shift");
    pub const MidiInfo: Do = Do("midi.info");
    pub const MidiTranspose: Do = Do("midi.transpose");
    pub const MidiSynth: Do = Do("midi.synth");
    pub const FileText: Do = Do("file.to-text");
    pub const TextFile: Do = Do("file.from-text");
    pub const TableColumn: Do = Do("file.table-column");
}

pub struct Ability {
    pub does: Do,
    /// What it takes and gives.
    pub sig: Def,
    /// Inputs that are made only when it picks them.
    pub lazy: Vec<usize>,
}

/// The list as it is in the app.
pub const LIST: &str = include_str!("../../abilities.json");

fn all() -> &'static HashMap<&'static str, &'static Ability> {
    static ALL: OnceLock<HashMap<&'static str, &'static Ability>> = OnceLock::new();
    ALL.get_or_init(|| {
        let list: Value = serde_json::from_str(LIST).expect("abilities.json");
        let one = |(k, v): (&String, &Value)| {
            let (name, sig) = (word(k), signature(v).unwrap_or_else(|e| panic!("abilities.json: {k}: {e}")));
            let lazy = v["lazy"].as_array().into_iter().flatten().filter_map(|l| sig.inputs.iter().position(|s| Some(s.key) == l.as_str())).collect();
            (name, &*Box::leak(Box::new(Ability { does: Do(name), sig, lazy })))
        };
        list.as_object().expect("abilities.json").iter().map(one).collect()
    })
}

/// The choices an ability's option has.
#[cfg(test)]
pub fn choices(of: Do, key: &str) -> &'static [&'static str] {
    match super::def(of).widget(key) {
        Some(super::W::Combo { src: super::Src::Fixed(l), .. }) => l,
        _ => panic!("{of:?} has no choice {key}"),
    }
}

/// The ability of a name (`None`: this app does not have it).
pub fn of(name: &str) -> Option<&'static Ability> {
    all().get(name).copied()
}
