//! Speech from text: OmniVoice (speech_omni.rs), Qwen3-TTS (speech_qwen.rs), VoxCPM (speech_vox.rs), Drama 3 (speech_fish.rs), Kokoro (speech_kokoro.rs), Chatterbox (speech_chatter.rs). What is the same for all of them is here: who speaks (voices.rs), a
//! text as its lines (script.rs), numbers and signs written out (spoken/), long texts in pieces, the lines as one sound (speech_join.rs), sound sent while it is made.
//! A model gets lines, each of one voice, and gives samples (Drama 3 says all lines of a text in one go). Nodes of the graph (graph.rs), and calls of the inference API that build such a graph:
//!
//!   load-speech {model, loras, precision} -> the model ("": the first in the speech_models folder); loras: [[file, strength], ..] or [{file, strength}, ..]
//!   speak       {model, text, voice_1, voice_2, .. | audio, ref_text, voice, instructions, language, speed, duration, normalize, piece, pause, sample_rate, seed, ..}
//!               -> a WAV a text, the lines' times as an .srt file. What a model takes beside these: its `TAKES`
//!   voice, keep-voice: voices.rs
//!   change-voice {model, source, voice_1 | audio | voice, steps, seed} -> a recording said anew in another voice (Chatterbox: speech_chatter.rs)
//!   sound-file  {sound, format: wav | mp3 | flac | opus | aac | pcm} -> the same sound as another file
//!
//!   POST /v1/audio/speech/changes {model, source, ref_audio | voice, ..}: a recording in another voice
//!   POST /v1/audio/speech (OpenAI's, with the voices, the language and what else a model takes beside it), POST /v1/audio/speech/batch
//!   GET /v1/audio/models: the official files, what is in the model folders, the languages, the attributes of a voice

use crate::api::{err, room_for, ApiResult};
use crate::graph::{at, Ctx, Inputs, Item, Prompt};
use crate::jobs::{decode_b64, ffmpeg_out, Output};
use crate::models::{self, ModelDirs};
use crate::official::Official;
use crate::script::{self, Part};
use crate::speech_join::{srt, Join};
use crate::speech_text as words;
use crate::state::App;
use crate::voices::{self, Take, Voice};
use crate::{pcm, speech_chatter, speech_fish, speech_kokoro, speech_omni, speech_qwen, speech_vox, spoken};
use anyhow::{anyhow, bail, Context, Result};
use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Map, Value};
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

pub const KIND: &str = "speech_models";
/// A reference longer than this is a mistake: the models want 3 to 10 seconds of a voice.
pub const MAX_REFERENCE: usize = 60;

/// The publishers' own files, read off their pages on 2026-12-23. OmniVoice's folder has the model (2,450,344,112 bytes), its tokenizer and
/// its codec (audio_tokenizer/, 805,665,628 bytes).
pub const OFFICIAL: &[Official] = &[
    Official { name: "OmniVoice", url: "https://huggingface.co/k2-fsa/OmniVoice", bytes: 3_267_433_726, licence: "CC-BY-NC", tasks: &["speech"] },
    // Qwen3-TTS: the folder has the model, its tokenizer's files and its codec (speech_tokenizer/)
    Official { name: "Qwen3-TTS 1.7B Base", url: "https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base", bytes: 4_544_170_364, licence: "Apache-2.0", tasks: &["speech"] },
    Official { name: "Qwen3-TTS 1.7B CustomVoice", url: "https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", bytes: 4_520_159_586, licence: "Apache-2.0", tasks: &["speech"] },
    Official { name: "Qwen3-TTS 1.7B VoiceDesign", url: "https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", bytes: 4_520_159_099, licence: "Apache-2.0", tasks: &["speech"] },
    Official { name: "Qwen3-TTS 0.6B Base", url: "https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base", bytes: 2_516_100_892, licence: "Apache-2.0", tasks: &["speech"] },
    Official { name: "Qwen3-TTS 0.6B CustomVoice", url: "https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice", bytes: 2_498_383_610, licence: "Apache-2.0", tasks: &["speech"] },
    // VoxCPM2: the folder has the model, its tokenizer and its audio VAE (audiovae.pth); bytes of these and config.json, read on 2026-12-24
    Official { name: "VoxCPM2", url: "https://huggingface.co/openbmb/VoxCPM2", bytes: 4_960_712_822, licence: "Apache-2.0", tasks: &["speech"] },
    // (these two follow a recording with its words only)
    Official { name: "VoxCPM 1.5", url: "https://huggingface.co/openbmb/VoxCPM1.5", bytes: 1_953_219_921, licence: "Apache-2.0", tasks: &["speech"] },
    Official { name: "VoxCPM 0.5B", url: "https://huggingface.co/openbmb/VoxCPM-0.5B", bytes: 1_609_872_178, licence: "Apache-2.0", tasks: &["speech"] },
    // Drama 3: the folder has the model (15 files, 39.6 GB), its tokenizer and its codec (codec.pth, 1.87 GB); read on 2026-12-24
    Official { name: "Drama 3", url: "https://huggingface.co/fishaudio/drama-3", bytes: 41_490_000_000, licence: "Fish Audio Community (commercial use free below USD 500,000 a year)", tasks: &["speech"] },
    // Kokoro: model, config.json, voices/ (its page read on 2026-12-24)
    Official { name: "Kokoro 82M", url: "https://huggingface.co/hexgrad/Kokoro-82M", bytes: 355_479_286, licence: "Apache-2.0", tasks: &["speech"] },
    Official { name: "Kokoro 82M v1.1 (Chinese)", url: "https://huggingface.co/hexgrad/Kokoro-82M-v1.1-zh", bytes: 381_154_385, licence: "Apache-2.0", tasks: &["speech"] },
    // Chatterbox: the files its package fetches; read on 2026-12-25. (Its makers call it retired since August 2026: no more updates)
    Official { name: "Chatterbox", url: "https://huggingface.co/ResembleAI/chatterbox", bytes: 3_191_966_992, licence: "MIT", tasks: &["speech"] },
    Official { name: "Chatterbox Multilingual v3", url: "https://huggingface.co/ResembleAI/chatterbox", bytes: 3_208_267_858, licence: "MIT", tasks: &["speech"] },
    Official { name: "Chatterbox Turbo", url: "https://huggingface.co/ResembleAI/chatterbox-turbo", bytes: 2_987_680_596, licence: "MIT", tasks: &["speech"] },
    Official { name: "Chatterbox Nano", url: "https://huggingface.co/ResembleAI/chatterbox-nano", bytes: 1_942_099_748, licence: "MIT", tasks: &["speech"] },
    // what takes the noise out of a recording (pytorch_model.bin alone; its page read on 2026-12-24)
    Official { name: "ZipEnhancer", url: "https://www.modelscope.cn/models/iic/speech_zipenhancer_ans_multiloss_16k_base", bytes: 8_424_575, licence: "Apache-2.0", tasks: &["speech"] },
];

/// A speech model or a codec, by its tensors' names (and its config.json): role, family, kind. (GGUF files: speech_gguf.rs)
pub fn recognise(path: &Path, keys: &[&str]) -> Option<(&'static str, &'static str, &'static str)> {
    let has = |l: &[&str]| l.iter().all(|k| keys.contains(k));
    if has(&["audio_embeddings.weight", "audio_heads.weight", "llm.embed_tokens.weight"]) {
        return Some(("speech", speech_omni::FAMILY, ""));
    }
    if has(&["quantizer.quantizers.0.codebook.embed", "fc2.weight", "semantic_model.encoder.layer_norm.weight"]) {
        return Some(("speech_codec", "higgs2", ""));
    }
    if has(&["talker.model.codec_embedding.weight", "talker.code_predictor.model.norm.weight"]) {
        return Some(("speech", speech_qwen::FAMILY, speech_qwen::kind(path, has(&["speaker_encoder.fc.weight"]))));
    }
    if has(&["decoder.pre_transformer.input_proj.weight", "decoder.quantizer.rvq_first.output_proj.weight"]) {
        return Some(("speech_codec", speech_qwen::CODEC, ""));
    }
    if has(&["base_lm.embed_tokens.weight", "residual_lm.norm.weight", "feat_decoder.estimator.in_proj.weight"]) {
        // (1.5 and 0.5B have no such projection)
        return Some(("speech", speech_vox::FAMILY, if has(&["fusion_concat_proj.weight"]) { "" } else { "first" }));
    }
    if has(&["encoder.block.0.bias", "encoder.fc_mu.bias", "decoder.model.1.bias"]) {
        return Some(("speech_codec", speech_vox::CODEC, if has(&["decoder.sr_cond_model.2.scale_embed.weight"]) { "" } else { "first" }));
    }
    // (its own names, or below "generator.")
    if keys.iter().any(|k| k.ends_with("TSConformer.encoders.0.f_layers.0.self_attn_weights.linear_pos.weight")) {
        return Some(("denoiser", voices::DENOISER, ""));
    }
    if speech_kokoro::is_kokoro(keys) {
        return Some(("speech", speech_kokoro::FAMILY, ""));
    }
    speech_chatter::recognise(keys).or_else(|| speech_fish::recognise(keys))
}

/// Which speech model a LoRA is for ("": none of them, or its names do not say).
pub fn lora_family(keys: &[&str]) -> &'static str {
    let any = |l: &[&str]| keys.iter().any(|k| l.iter().any(|m| k.contains(m)));
    if any(&["base_lm.layers.", "residual_lm.layers.", "feat_decoder.estimator.decoder.layers."]) {
        speech_vox::FAMILY
    } else if any(&["code_predictor.", "talker.model.layers."]) {
        speech_qwen::FAMILY
    } else if any(&["model.llm.layers.", "audio_heads."]) || keys.iter().any(|k| k.starts_with("llm.layers.")) {
        speech_omni::FAMILY
    } else if speech_fish::is_lora(keys) {
        speech_fish::FAMILY
    } else if any(&["tfmr.layers.", "tfmr.h.", "cond_enc.spkr_enc."]) {
        speech_chatter::FAMILY
    } else {
        ""
    }
}

/// What of a request a model takes beside what is the same for all (`COMMON`).
pub fn takes(family: &str) -> &'static [&'static str] {
    match family {
        speech_omni::FAMILY => speech_omni::TAKES,
        speech_qwen::FAMILY => speech_qwen::TAKES,
        speech_vox::FAMILY => speech_vox::TAKES,
        speech_fish::FAMILY => speech_fish::TAKES,
        speech_kokoro::FAMILY => speech_kokoro::TAKES,
        speech_chatter::FAMILY => speech_chatter::TAKES,
        _ => &[],
    }
}
/// ... and what every one takes: the lines, their voices and the sound around them are not the models' own.
pub const COMMON: &[&str] = &["voice", "instructions", "ref_audio", "ref_text", "voices", "language", "speed", "duration", "normalize", "script", "piece", "pause", "sample_rate", "seed"];

/// A family by the name people know it by.
fn called(family: &str) -> &'static str {
    match family {
        speech_omni::FAMILY => "OmniVoice",
        speech_qwen::FAMILY => "Qwen3-TTS",
        speech_vox::FAMILY => "VoxCPM",
        speech_fish::FAMILY => "Drama 3",
        speech_kokoro::FAMILY => "Kokoro",
        speech_chatter::FAMILY => "Chatterbox",
        _ => "this model",
    }
}

/// What a listing says a model can do, for a node that shows that and nothing else. `takes`: the options of its own.
pub fn can(path: &Path, i: &models::Info) -> Value {
    let mut v = match i.family {
        speech_omni::FAMILY => json!({"reference": true, "traits": true}),
        speech_qwen::FAMILY => speech_qwen::can(path),
        speech_vox::FAMILY => speech_vox::can(i.kind),
        speech_fish::FAMILY => speech_fish::can(),
        speech_kokoro::FAMILY => speech_kokoro::can(path),
        speech_chatter::FAMILY => speech_chatter::can(path),
        _ => return Value::Null,
    };
    // (one whose kinds take different things says so itself)
    if v["takes"].is_null() {
        v["takes"] = json!(takes(i.family));
    }
    v["streams"] = json!(true);
    if v["loras"].is_null() {
        v["loras"] = json!(i.family != speech_kokoro::FAMILY);
    }
    v
}

// ------------------------------------------------------------------ the model's files

/// Load Speech Model (path None: the first there is).
#[derive(Default)]
pub struct SpeechModel {
    pub path: Option<PathBuf>,
    pub precision: Value,
    pub loras: Vec<(PathBuf, f32)>,
}

/// A model's file by its name in the folder; its own folder's name does too.
pub fn named(dirs: &ModelDirs, name: &str) -> Result<Option<PathBuf>> {
    if name.is_empty() {
        return Ok(None);
    }
    let inside = |f: &str| dirs.resolve(KIND, &format!("{name}/{f}"));
    // (a model in several files goes by its first)
    let found = dirs.resolve(KIND, name).filter(|p| crate::packed::is_file(p)).or_else(|| inside("model.safetensors")).or_else(|| (2..=9).find_map(|n| inside(&format!("model-00001-of-{n:05}.safetensors")))).or_else(|| inside("model.safetensors.index.json"));
    // (a folder of files with names of their own: GGUF, pytorch_model.bin)
    let found = found.or_else(|| {
        let within = format!("{}/", name.trim_end_matches('/'));
        dirs.entries(KIND).into_iter().filter(|e| e.2.starts_with(&within)).map(|(_, d, n)| d.join(n)).find(|p| matches!(models::classify(p).role, "speech" | "asr"))
    });
    found.map(Some).ok_or_else(|| anyhow!("{name} is not in the model folders"))
}

/// The model that speaks, and its family: the one named, else the first there is.
pub fn speaks(dirs: &ModelDirs, m: &SpeechModel) -> Result<(PathBuf, &'static str)> {
    let model = match &m.path {
        Some(p) => {
            let i = models::classify(p);
            if i.role != "speech" {
                bail!("{} is not a model that speaks{}", p.display(), if i.what.is_empty() { String::new() } else { format!(" ({})", i.what) });
            }
            p.clone()
        }
        None => dirs.first(KIND, |p| models::classify(p).role == "speech").map(|f| f.1).ok_or_else(|| anyhow!("no model that speaks in the {KIND} folder"))?,
    };
    let family = models::classify(&model).family;
    Ok((model, family))
}

/// Speech models a request or a node names with their files read: one arm a family.
enum Speaker {
    Omni(speech_omni::Files),
    Qwen(speech_qwen::Files),
    Vox(speech_vox::Files),
    Fish(speech_fish::Files),
    Kokoro(speech_kokoro::Files),
    Chatter(speech_chatter::Files),
}

impl Speaker {
    /// (reads headers, configs and tokenizers)
    fn read(app: &App, dirs: &ModelDirs, model: &Path, family: &str) -> Result<Self> {
        Ok(match family {
            speech_omni::FAMILY => Speaker::Omni(speech_omni::files(app, dirs, model)?),
            speech_qwen::FAMILY => Speaker::Qwen(speech_qwen::files(app, dirs, model)?),
            speech_vox::FAMILY => Speaker::Vox(speech_vox::files(app, dirs, model)?),
            speech_fish::FAMILY => Speaker::Fish(speech_fish::files(app, model)?),
            speech_kokoro::FAMILY => Speaker::Kokoro(speech_kokoro::files(model)?),
            speech_chatter::FAMILY => Speaker::Chatter(speech_chatter::files(app, model)?),
            f => bail!("{} is of a kind no node speaks with ({f})", model.display()),
        })
    }
    /// Samples a second of what it says.
    fn rate(&self) -> u32 {
        match self {
            Speaker::Omni(_) => speech_omni::RATE,
            Speaker::Qwen(_) => speech_qwen::RATE,
            Speaker::Vox(f) => f.rate,
            Speaker::Fish(_) => speech_fish::RATE,
            Speaker::Kokoro(_) => speech_kokoro::RATE,
            Speaker::Chatter(_) => speech_chatter::RATE,
        }
    }
    /// Whether it can be told how fast to speak, or (`long`) how long.
    fn paces(&self, long: bool) -> bool {
        matches!(self, Speaker::Omni(_)) || matches!(self, Speaker::Kokoro(_)) && !long
    }
    /// Seconds above which a text is said in pieces, and how long those are. None: it cuts texts itself, or must not.
    fn cuts(&self) -> Option<(f64, f64)> {
        match self {
            Speaker::Omni(_) => None,
            Speaker::Qwen(f) => f.cuts(),
            Speaker::Vox(_) => Some(speech_vox::CUTS),
            Speaker::Fish(_) | Speaker::Kokoro(_) => None,
            Speaker::Chatter(_) => Some(speech_chatter::CUTS),
        }
    }
    /// Whether it has a voice of this name itself.
    fn knows(&self, voice: &str) -> bool {
        match self {
            Speaker::Qwen(f) => f.knows(voice),
            Speaker::Kokoro(f) => f.knows(voice),
            _ => false,
        }
    }
}

// ------------------------------------------------------------------ what a model is asked

/// What one voice says in one go.
#[derive(Clone, Debug, Default)]
pub struct Line {
    pub text: String,
    /// which of the cast
    pub who: usize,
    /// how, instead of the voice's own way ("": that one)
    pub how: String,
    pub seed: u64,
    /// for a model that can be told: the pace, or how many seconds it shall take
    pub speed: f64,
    pub seconds: Option<f64>,
    /// which of the texts it is of; whether it goes on from the line before it without a silence (a model that says a text in one go)
    pub of: usize,
    pub with: bool,
}

/// All there is to say.
#[derive(Default)]
pub struct Task {
    pub cast: Vec<Voice>,
    /// every text has a voice of its own (its lines': no text is said by all of them)
    pub each: bool,
    pub lines: Vec<Line>,
    /// seconds of a piece of a long text, if a request says so (0: never cut)
    pub piece: Option<f64>,
    /// {"speech": {w, a}}
    pub precision: Value,
    pub loras: Vec<(PathBuf, f32)>,
}

impl Task {
    /// What every command of the engine has.
    pub fn head(&self, cmd: &mut Value) {
        cmd["precision"] = self.precision.clone();
        if !self.loras.is_empty() {
            cmd["loras"] = self.loras.iter().map(|(p, s)| json!({"path": p, "strength": s})).collect();
        }
    }
}

/// A line's sound (empty where it was heard bit by bit, or is in the sound of the line it goes on from) and the seed it was made with.
#[derive(Default)]
pub struct Made {
    pub samples: Vec<f32>,
    pub seed: u64,
    /// what else is to be known of the sound (a line's that begins one)
    pub own: Map<String, Value>,
}

/// Gets what is new of a line's sound: the samples, the line, whether that is all of it. The lines come in their order.
pub type Hear<'a> = &'a (dyn Fn(&[f32], usize, bool) + Send + Sync);

/// A number a node was given, or its default.
pub fn number(ins: &Inputs<'_>, key: &str, def: f64, lo: f64, hi: f64) -> Result<f64> {
    let v = ins.f(key).unwrap_or(def);
    if !(lo..=hi).contains(&v) {
        bail!("{key} lies between {lo} and {hi}");
    }
    Ok(v)
}

/// The engine's sounds of these lengths out of its file, which goes.
pub fn samples_in(file: &Path, lens: &[usize]) -> Result<Vec<Vec<f32>>> {
    let raw = std::fs::read(file).context("the engine's sound cannot be read")?;
    let _ = std::fs::remove_file(file);
    let mut all = pcm::floats(&raw).into_iter();
    if all.len() != lens.iter().sum::<usize>() {
        bail!("the engine gave {} samples, not {}", all.len(), lens.iter().sum::<usize>());
    }
    Ok(lens.iter().map(|n| all.by_ref().take(*n).collect()).collect())
}

/// The lengths a finished command tells, `n` of them.
pub fn lengths(done: &Value, n: usize) -> Result<Vec<usize>> {
    let l: Vec<usize> = done["samples"].as_array().into_iter().flatten().filter_map(Value::as_u64).map(|n| n as usize).collect();
    if l.len() != n {
        bail!("the engine gave {} sounds, not {n}", l.len());
    }
    Ok(l)
}

/// Samples as the engine reads them.
pub async fn put(file: PathBuf, x: Vec<f32>, rate: u32, to: u32) -> Result<PathBuf> {
    tokio::task::spawn_blocking(move || -> Result<PathBuf> {
        let x = pcm::resample(&x, rate, to);
        if x.iter().all(|v| v.abs() < 1e-4) {
            bail!("nothing is to be heard in the reference sound");
        }
        std::fs::write(&file, x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        Ok(file)
    })
    .await?
}

/// The samples of a WAV of fp32 as ffmpeg writes it to a pipe (its lengths unknown): the mean of its channels, the rate.
#[cfg(test)]
pub(crate) fn floats_of_wav(b: &[u8]) -> Option<(Vec<f32>, u32)> {
    let (at, ch, rate) = crate::media::head(b)?;
    Some((pcm::floats(&b[at..]).chunks_exact(ch).map(|f| f.iter().sum::<f32>() / ch as f32).collect(), rate))
}

// ------------------------------------------------------------------ the nodes

/// The inputs a node cannot do without (graph.rs `required`).
pub fn required(ty: &str) -> Option<&'static [(&'static str, &'static str)]> {
    Some(match ty {
        "speak" => &[("model", "a speech model")],
        "sound-file" => &[("sound", "sound")],
        "keep-voice" => &[("voice", "a voice")],
        _ => return speech_chatter::required(ty),
    })
}

pub fn title(ty: &str) -> Option<&'static str> {
    Some(match ty {
        "load-speech" => "Load Speech Model",
        "speak" => "Text to Speech",
        "sound-file" => "Sound File",
        _ => return voices::title(ty).or_else(|| speech_chatter::title(ty)),
    })
}

/// Files with strengths, as nodes and requests name LoRAs.
fn loras(dirs: &ModelDirs, v: Option<&Value>) -> Result<Vec<(PathBuf, f32)>> {
    let mut out = Vec::new();
    for l in v.and_then(Value::as_array).into_iter().flatten() {
        let (file, s) = match l {
            Value::Array(p) => (p.first().and_then(Value::as_str), p.get(1).and_then(Value::as_f64)),
            Value::Object(o) => (["file", "name"].iter().find_map(|k| o.get(*k).and_then(Value::as_str)), o.get("strength").and_then(Value::as_f64)),
            v => (v.as_str(), None),
        };
        let (file, s) = (file.unwrap_or_default(), s.unwrap_or(1.0));
        if file.is_empty() || s == 0.0 {
            continue;
        }
        // (a PEFT folder goes by its name too)
        let p = dirs.resolve("loras", file).filter(|p| crate::packed::is_file(p)).or_else(|| ["adapter_model.safetensors", "lora_weights.safetensors", "lora_weights.ckpt", "adapter.safetensors"].iter().find_map(|n| dirs.resolve("loras", &format!("{file}/{n}"))));
        out.push((p.ok_or_else(|| anyhow!("LoRA {file} is not in the model folders"))?, s as f32));
    }
    Ok(out)
}

/// Runs one of this file's nodes (None: another's).
pub async fn run_node(ctx: &Ctx<'_>, ty: &str, ins: &Inputs<'_>) -> Result<Option<Vec<Vec<Item>>>> {
    Ok(Some(match ty {
        "load-speech" => {
            let dirs = ctx.app.inst().dirs();
            let path = named(&dirs, &ins.str_("model"))?;
            vec![vec![Item::Speech(Arc::new(SpeechModel { path, precision: ins.lit("precision").cloned().unwrap_or(Value::Null), loras: loras(&dirs, ins.lit("loras"))? }))]]
        }
        "speak" => speak(ctx, ins, None).await?,
        "sound-file" => vec![sound_files(ctx, ins).await?],
        "change-voice" => return speech_chatter::run_node(ctx, ty, ins).await,
        _ => return voices::run_node(ctx, ty, ins).await,
    }))
}

/// A sound some node or client gave, as a file for ffmpeg; gone with this.
pub struct Given(pub PathBuf);
impl Drop for Given {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

pub async fn given(ctx: &Ctx<'_>, it: &Item, what: &str) -> Result<Given> {
    let src = Given(ctx.file("sound.in"));
    match it {
        Item::Media(s) => {
            let (s, to) = (s.clone(), src.0.clone());
            let why = format!("{what} is not valid base64");
            tokio::task::spawn_blocking(move || -> Result<()> { Ok(std::fs::write(&to, decode_b64(&s).context(why)?)?) }).await??
        }
        Item::Video(o) | Item::File(o) => tokio::fs::write(&src.0, &o.bytes).await?,
        _ => bail!("\"audio\" is connected to {}", it.kind()),
    }
    Ok(src)
}

/// ... as samples: the mean of its channels, its rate. `most` seconds of it, or an error.
pub async fn heard(ctx: &Ctx<'_>, it: &Item, what: &str, most: usize) -> Result<(Vec<f32>, u32)> {
    let r = crate::media::mono(&given(ctx, it, what).await?.0, what, most, None).await;
    r.map_err(|e| if most == MAX_REFERENCE && e.to_string().contains("longer than") { anyhow!("{e}: 3 to 10 are best") } else { e })
}

/// Samples [from, to) of a file of fp32 that is still being written.
pub fn part(p: &Path, from: usize, to: usize) -> Result<Vec<f32>> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(p)?;
    f.seek(SeekFrom::Start(from as u64 * 4))?;
    let mut b = vec![0u8; (to - from) * 4];
    f.read_exact(&mut b)?;
    Ok(pcm::floats(&b))
}

/// Who speaks: the voices wired in, or one for each of the longest list of a node's own inputs, the shorter going round. -> them, and whether a text may call them by name
pub(crate) fn cast(ins: &Inputs<'_>, texts: usize) -> Result<(Vec<Voice>, bool)> {
    let mut wired: Vec<Voice> = Vec::new();
    for name in std::iter::once("voices".to_owned()).chain((1..=32).map(|k| format!("voice_{k}"))) {
        for it in ins.list(&name) {
            match it {
                Item::Voice(v) => wired.push((*v).clone()),
                it => bail!("\"{name}\" is connected to {}", it.kind()),
            }
        }
    }
    let (sounds, said, voices, hows, langs) = (ins.list("audio"), ins.texts("ref_text"), ins.texts("voice"), ins.texts("instructions"), ins.texts("language"));
    if !wired.is_empty() {
        if !sounds.is_empty() {
            bail!("give either voices or a reference sound");
        }
        // (what the node itself says holds for the voices that say nothing of it)
        for v in &mut wired {
            for (to, l) in [(&mut v.how, &hows), (&mut v.language, &langs)] {
                if to.trim().is_empty() {
                    *to = l.first().cloned().unwrap_or_default();
                }
            }
        }
        return Ok((wired, true));
    }
    let n = texts.max(sounds.len()).max(voices.len()).max(hows.len());
    let own = |k: usize| Voice {
        takes: at(&sounds, k).map(|sound| Take { sound, words: at(&said, k % sounds.len()).unwrap_or_default() }).into_iter().collect(),
        voice: at(&voices, k).unwrap_or_default(),
        how: at(&hows, k).unwrap_or_default(),
        language: at(&langs, k).unwrap_or_default(),
        ..Voice::default()
    };
    Ok(((0..n).map(own).collect(), false))
}

/// A voice that is only a name: the one kept under it.
fn kept(dirs: &ModelDirs, s: &Speaker, v: Voice) -> Result<Voice> {
    if !v.takes.is_empty() || !v.mix.is_empty() || v.voice.trim().is_empty() || s.knows(&v.voice) {
        return Ok(v);
    }
    let Some(mut k) = voices::called(dirs, &v.voice)? else { return Ok(v) };
    k.kept &= v.how.trim().is_empty();
    for (to, own) in [(&mut k.name, v.name), (&mut k.how, v.how), (&mut k.language, v.language)] {
        if !own.trim().is_empty() {
            *to = own;
        }
    }
    k.ahead = v.ahead;
    Ok(k)
}

/// A sound's lines among all of them, the silences in front of each and behind the last.
#[derive(Default, Debug)]
struct Sound {
    from: usize,
    gaps: Vec<f64>,
    tail: f64,
}

/// How texts are said.
struct How {
    normalize: bool,
    /// names of the cast in a text say who speaks
    script: bool,
    /// seconds between two lines, two pieces
    pause: f64,
    piece: Option<f64>,
    seed: u64,
    /// the model says a text in one go; every line is to be a sound of its own
    together: bool,
    apart: bool,
}

/// The texts as lines: their voices and silences, numbers written out, long ones in pieces.
fn lines(texts: &[String], n: usize, cast: &[Voice], h: &How, cuts: Option<(f64, f64)>) -> Result<(Vec<Line>, Vec<Sound>)> {
    let names: Vec<String> = if h.script { cast.iter().map(|v| v.name.clone()).collect() } else { Vec::new() };
    let (mut out, mut sounds) = (Vec::new(), Vec::new());
    for k in 0..n {
        let text = at(texts, k).unwrap_or_default();
        let mut s = Sound { from: out.len(), ..Sound::default() };
        let mut rest: Option<f64> = None;
        let mut parts = script::parts(&text, &names);
        if h.apart {
            let line = |p: Part| match p {
                Part::Say { who, how, text } => speech_fish::lines_of(&text).into_iter().map(|text| Part::Say { who, how: how.clone(), text }).collect(),
                rest => vec![rest],
            };
            parts = parts.into_iter().flat_map(line).collect();
        }
        // (a silence between two lines: they come apart)
        let said = |p: &&Part| matches!(p, Part::Say { .. });
        let within = parts.iter().rposition(|p| said(&p)).zip(parts.iter().position(|p| said(&p))).is_some_and(|(b, a)| parts[a..b].iter().any(|p| !said(&p)));
        let together = h.together && !h.apart && !within;
        // (the blanks around a mark or a name are nobody's)
        let cut = parts.len() > 1;
        for p in parts {
            let (who, how, text) = match p {
                Part::Rest(t) => {
                    rest = Some(rest.unwrap_or(0.0) + t);
                    continue;
                }
                Part::Say { who, how, text } => (who.unwrap_or(k % cast.len()), how, if cut { text.trim().to_owned() } else { text }),
            };
            let text = if h.normalize { spoken::written_out(&text, &cast[who].language) } else { text };
            for t in in_pieces(&text, cuts, h.piece) {
                let first = s.gaps.is_empty();
                if h.apart && !first {
                    sounds.push(std::mem::replace(&mut s, Sound { from: out.len(), ..Sound::default() }));
                }
                let first = s.gaps.is_empty();
                s.gaps.push(rest.take().unwrap_or(if first || together { 0.0 } else { h.pause }));
                let j = (s.gaps.len() - 1) as u64;
                out.push(Line { text: t, who, how: how.clone(), seed: h.seed.wrapping_add(k as u64).wrapping_add(j << 20), speed: 1.0, seconds: None, of: k, with: together && !first });
            }
        }
        if s.gaps.is_empty() {
            bail!("no text to say");
        }
        s.tail = rest.unwrap_or(0.0);
        sounds.push(s);
    }
    Ok((out, sounds))
}

/// A long text cut at the ends of its sentences.
fn in_pieces(text: &str, cuts: Option<(f64, f64)>, asked: Option<f64>) -> Vec<String> {
    let Some((whole, each)) = cuts else { return vec![text.to_owned()] };
    let (whole, each) = match asked {
        None => (whole, each),
        Some(s) if s > 0.0 => (s, s),
        Some(_) => return vec![text.to_owned()],
    };
    let seconds = words::frames_for(text, None, 1.0) as f64 / 25.0;
    if seconds <= whole {
        return vec![text.to_owned()];
    }
    // (as many as are needed, all of about one length)
    let n = (seconds / each).ceil();
    let l = words::pieces(text, (text.chars().count() as f64 / n * 1.1).ceil() as usize, 3);
    if l.is_empty() { vec![text.to_owned()] } else { l }
}

/// A sound for every text, all of them spoken at once where the model can; the shorter of the lists of texts and voices goes round. And the lines' times.
pub(crate) async fn speak(ctx: &Ctx<'_>, ins: &Inputs<'_>, dialogue: Option<&'static crate::plugins::Here>) -> Result<Vec<Vec<Item>>> {
    let dirs = ctx.app.inst().dirs();
    let m = if dialogue.is_some() {
        let path = named(&dirs, &ins.str_("model"))?.ok_or_else(|| anyhow!("select a Drama 3 model"))?;
        Arc::new(SpeechModel { path: Some(path), precision: ins.lit("precision").cloned().unwrap_or(Value::Null), loras: loras(&dirs, ins.lit("loras"))? })
    } else {
        ins.one("model", "a speech model", |i| if let Item::Speech(m) = i { Some(m.clone()) } else { None })?
    };
    let mut prec = korat_pictures::precision::Precision::default();
    let mut experts = Value::Null;
    if let Some(mut over) = crate::graph::nested_precision(&[&m.precision]) {
        // (a mixture's: Drama 3's)
        experts = over.as_object_mut().and_then(|o| o.remove("experts")).unwrap_or(Value::Null);
        prec.overlay(&over)?;
    }
    prec.check()?;
    let mut texts = ins.texts("text");
    if texts.iter().all(|t| t.trim().is_empty()) {
        // (another take of a sound made here: the same words)
        if let Some(Item::File(o)) = ins.list("before").last() {
            texts = o.params["text"].as_str().map(|t| vec![t.to_owned()]).unwrap_or_default();
        }
    }
    if texts.is_empty() || texts.iter().any(|t| t.trim().is_empty()) {
        bail!("no text to say");
    }
    let (who, scripted) = cast(ins, texts.len())?;
    let (app, of) = (ctx.app.clone(), m.clone());
    let (s, who) = tokio::task::spawn_blocking(move || -> Result<(Speaker, Vec<Voice>)> {
        let (path, family) = speaks(&dirs, &of)?;
        if dialogue.is_some() && family != speech_fish::FAMILY {
            bail!("the dialogue graph requires a Drama 3 model");
        }
        for (l, _) in &of.loras {
            let f = models::family("loras", l);
            if !f.is_empty() && f != family {
                bail!("LoRA {} is not for {}", crate::instance::file_name(l), called(family));
            }
        }
        let s = Speaker::read(&app, &dirs, &path, family)?;
        let who = who.into_iter().map(|v| kept(&dirs, &s, v)).collect::<Result<_>>()?;
        Ok((s, who))
    })
    .await??;
    let fish = matches!(s, Speaker::Fish(_));
    if !fish {
        if let Some(k) = ["before", "mend"].iter().find(|k| ins.wired(k)) {
            bail!("a recording as \"{k}\" is for a model that hears what was said before: Drama 3");
        }
        if !experts.is_null() {
            bail!("only a mixture has a precision for its experts: Drama 3");
        }
    }
    let each = !(scripted && ins.b("script", true));
    // (voices told in words are part of a scene, whose lines begin with their names as they stand)
    let scripted = scripted && !(fish && speech_fish::played(&who, &ins.str_("scene")));
    let speed = number(ins, "speed", 1.0, 0.1, 10.0)?;
    let long = ins.f("duration").filter(|d| *d > 0.0);
    if long.is_some_and(|d| d > speech_omni::MAX_SECONDS) {
        bail!("the length lies below {} seconds", speech_omni::MAX_SECONDS);
    }
    let how = How { normalize: ins.b("normalize", false), script: scripted && ins.b("script", true), pause: number(ins, "pause", 0.25, 0.0, 60.0)?, piece: ins.f("piece"), seed: ins.f("seed").unwrap_or(0.0).max(0.0) as u64, together: fish, apart: fish && ins.b("lines", false) };
    if how.piece.is_some_and(|p| p != 0.0 && !(3.0..=600.0).contains(&p)) {
        bail!("a piece lies between 3 and 600 seconds (0: a text is never cut)");
    }
    let to = ins.f("sample_rate").filter(|r| *r > 0.0).map(|r| r as u32);
    if to.is_some_and(|r| !(8_000..=192_000).contains(&r)) {
        bail!("sample_rate lies between 8000 and 192000");
    }
    // (voices for a script are no reason to say a text once for each of them)
    let n = if scripted { texts.len() } else { texts.len().max(who.len()) };
    let (mut all, sounds) = lines(&texts, n, &who, &how, s.cuts())?;
    let alone = |k: usize| sounds[k].gaps.len() == 1;
    if s.paces(long.is_some()) {
        for (k, d) in sounds.iter().enumerate() {
            for l in &mut all[d.from..d.from + d.gaps.len()] {
                l.speed = if long.is_some() { 1.0 } else { speed };
                l.seconds = long.filter(|_| alone(k));
            }
        }
    }
    if let (true, Some(d)) = (fish, long) {
        // (a hint to it: the pace makes the rest up)
        for s in &sounds {
            if s.gaps.len() == 1 || all[s.from + 1].with {
                all[s.from].seconds = Some(d);
            }
        }
    }
    let mut precision = json!({"speech": prec.speech.json()});
    if !experts.is_null() {
        precision["experts"] = experts;
    }
    let t = Task { cast: who, each, lines: all, piece: how.piece, precision, loras: m.loras.clone() };
    let live = sounds.len() == 1 && ins.f("stream").is_some_and(|s| s > 0.0);
    if live && long.is_some() && !(s.paces(true) && alone(0)) {
        bail!("a length cannot be kept while the sound is sent: how long it gets is known at its end");
    }
    let pace = if s.paces(long.is_some()) || long.is_some() { 1.0 } else { speed };
    let joined = |k: usize, pace: f64| Join::new(s.rate(), to, pace, sounds[k].gaps.clone(), sounds[k].tail);
    let now = Mutex::new(joined(0, pace));
    let send = |x: &[f32], line: usize, end: bool| {
        let mut j = now.lock().unwrap();
        let (from, rate) = (j.out.len(), j.rate());
        let new = j.push(x, line, end);
        ctx.sound(new, from, rate);
    };
    let hear: Option<Hear<'_>> = if live { Some(&send) } else { None };
    let (made, timings) = match &s {
        Speaker::Omni(f) => speech_omni::say(ctx, ins, f, &t, hear).await?,
        Speaker::Qwen(f) => speech_qwen::say(ctx, ins, f, &t, hear).await?,
        Speaker::Vox(f) => speech_vox::say(ctx, ins, f, &t, hear).await?,
        Speaker::Fish(f) => speech_fish::say(ctx, ins, f, &t, hear, dialogue).await?,
        Speaker::Kokoro(f) => speech_kokoro::say(ctx, ins, f, &t, hear).await?,
        Speaker::Chatter(f) => speech_chatter::say(ctx, ins, f, &t, hear).await?,
    };
    if made.len() != t.lines.len() {
        bail!("{} lines were said, not {}", made.len(), t.lines.len());
    }
    let mut whole: Vec<Join> = Vec::new();
    if live {
        whole.push(now.into_inner().unwrap());
    } else {
        for (k, d) in sounds.iter().enumerate() {
            let own = &made[d.from..d.from + d.gaps.len()];
            // (a length the model could not be told: the pace that gives it, the silences as they are)
            let pace = match long.filter(|_| !(s.paces(true) && alone(k))) {
                Some(want) => {
                    let quiet = d.gaps.iter().sum::<f64>() + d.tail;
                    let long = own.iter().map(|m| m.samples.len()).sum::<usize>() as f64 / f64::from(s.rate());
                    let p = long / (want - quiet).max(1e-3);
                    if !(0.1..=10.0).contains(&p) {
                        bail!("what is to be said takes {:.1} seconds: {want} is too far from that", long + quiet);
                    }
                    p
                }
                None => pace,
            };
            let mut j = joined(k, pace);
            for (i, m) in own.iter().enumerate() {
                j.push(&m.samples, i, true);
            }
            whole.push(j);
        }
    }
    let mut out = vec![Vec::new(), Vec::new()];
    for (k, (j, d)) in whole.into_iter().zip(&sounds).enumerate() {
        if j.out.is_empty() || !j.whole() {
            bail!("the model said nothing: try another seed");
        }
        let own = &t.lines[d.from..d.from + d.gaps.len()];
        // (lines said in one go have one time; who said them, if it was one voice)
        let mut times: Vec<(f64, f64, String)> = Vec::new();
        let mut voice: Vec<Option<usize>> = Vec::new();
        // (a model that knows it says when each word of a line is said)
        let mut words: Vec<Value> = Vec::new();
        for (i, (l, (a, b))) in own.iter().zip(&j.times).enumerate() {
            let m = &made[d.from + i];
            let stretched = if m.samples.is_empty() { 1.0 } else { (b - a) / (m.samples.len() as f64 / f64::from(s.rate())) };
            let to = |t: &Value| ((a + t.as_f64().unwrap_or(0.0) * stretched) * 1000.0).round() / 1000.0;
            let said: Vec<Value> = m.own.get("words").and_then(Value::as_array).into_iter().flatten().map(|w| json!({"text": w["text"], "start": to(&w["start"]), "end": to(&w["end"])})).collect();
            if !l.with {
                words.push(json!(said));
            }
            match (times.last_mut(), voice.last_mut()) {
                (Some(t), Some(v)) if l.with => {
                    (t.1, t.2) = (*b, format!("{}\n{}", t.2, l.text));
                    *v = v.filter(|v| *v == l.who);
                }
                _ => {
                    times.push((*a, *b, l.text.clone()));
                    voice.push(Some(l.who));
                }
            }
        }
        let segments: Vec<Value> = times.iter().zip(&voice).zip(words).map(|(((a, b, text), who), words)| {
            let mut v = json!({"start": (a * 1000.0).round() / 1000.0, "end": (b * 1000.0).round() / 1000.0, "text": text.trim()});
            if let Some(name) = who.map(|w| &t.cast[w].name).filter(|n| !n.is_empty()) {
                v["speaker"] = json!(name);
            }
            if words.as_array().is_some_and(|w| !w.is_empty()) {
                v["words"] = words;
            }
            v
        }).collect();
        let rate = j.rate();
        let text = if how.apart { Some(own[0].text.clone()) } else { at(&texts, k) };
        let mut params = json!({"audio": true, "seconds": j.out.len() as f64 / f64::from(rate), "sample_rate": rate, "text": text, "seed": made[d.from].seed, "segments": segments, "timings": timings});
        params.as_object_mut().unwrap().extend(made[d.from].own.iter().filter(|(k, _)| *k != "words").map(|(k, v)| (k.clone(), v.clone())));
        let wav = tokio::task::spawn_blocking(move || pcm::wav(&j.out, rate)).await?;
        out[0].push(Item::File(Arc::new(Output { bytes: wav, mime: "audio/wav", width: 0, height: 0, seed: 0, params, timings: json!({}) })));
        out[1].push(Item::File(Arc::new(Output { bytes: srt(&times).into_bytes(), mime: "application/x-subrip", width: 0, height: 0, seed: 0, params: json!({}), timings: json!({}) })));
    }
    Ok(out)
}

/// The formats of OpenAI's call: its type, ffmpeg's words.
fn format(name: &str) -> Option<(&'static str, &'static [&'static str])> {
    Some(match name {
        "wav" => ("audio/wav", &[]),
        "mp3" => ("audio/mpeg", &["-c:a", "libmp3lame", "-b:a", "128k", "-f", "mp3"]),
        "flac" => ("audio/flac", &["-c:a", "flac", "-f", "flac"]),
        "opus" => ("audio/ogg", &["-c:a", "libopus", "-b:a", "64k", "-f", "ogg"]),
        "aac" => ("audio/aac", &["-c:a", "aac", "-b:a", "128k", "-f", "adts"]),
        "pcm" => ("audio/pcm", &["-c:a", "pcm_s16le", "-f", "s16le"]),
        _ => return None,
    })
}

pub fn known_format(name: &str) -> bool {
    format(name).is_some()
}

async fn sound_files(ctx: &Ctx<'_>, ins: &Inputs<'_>) -> Result<Vec<Item>> {
    let name = ins.str_("format");
    let (mime, how) = format(&name).ok_or_else(|| anyhow!("unknown sound format {name:?}: wav, mp3, flac, opus, aac or pcm"))?;
    let mut out = Vec::new();
    for it in ins.list("sound") {
        ctx.cancelled()?;
        let Item::File(o) = it else { bail!("\"sound\" is connected to {}", it.kind()) };
        if how.is_empty() {
            out.push(Item::File(o));
            continue;
        }
        let src = ctx.file("sound.wav");
        tokio::fs::write(&src, &o.bytes).await?;
        let mut args: Vec<&OsStr> = vec!["-v".as_ref(), "error".as_ref(), "-i".as_ref(), src.as_os_str()];
        args.extend(how.iter().map(OsStr::new));
        args.push("pipe:1".as_ref());
        let bytes = ffmpeg_out(&args).await;
        let _ = tokio::fs::remove_file(&src).await;
        out.push(Item::File(Arc::new(Output { bytes: bytes?, mime, width: 0, height: 0, seed: 0, params: o.params.clone(), timings: json!({}) })));
    }
    Ok(out)
}

// ------------------------------------------------------------------ the inference API

pub fn routes() -> Router<Arc<App>> {
    Router::new()
        .route("/v1/audio/speech", post(create))
        .route("/v1/audio/speech/batch", post(batch))
        .route("/v1/audio/speech/changes", post(change))
        .route("/v1/audio/models", get(official))
        .route("/v1/audio/speech/{id}/files/{k}", get(crate::studio::file))
        .merge(voices::routes())
}

async fn official(State(app): State<Arc<App>>) -> Json<Value> {
    let dirs = app.inst().dirs();
    let here = tokio::task::spawn_blocking(move || crate::admin::models_json(&dirs, &[KIND.to_owned()], None)).await.unwrap_or(Value::Null);
    let list: Vec<Value> = OFFICIAL.iter().map(|o| json!({"name": o.name, "url": o.url, "bytes": o.bytes, "licence": o.licence, "tasks": o.tasks})).collect();
    let names: Vec<Value> = here[KIND].as_array().into_iter().flatten().map(|m| json!({"name": m["name"], "role": m["role"], "family": m["family_name"], "format": m["format"], "bytes": m["bytes"], "takes": m["can"]["takes"]})).collect();
    let languages: Vec<Value> = words::languages().iter().map(|(id, name)| json!({"id": id, "name": name})).collect();
    Json(json!({"object": "list", "data": names, "official": list, "languages": languages, "voice_attributes": words::attributes()}))
}

/// Fields as other servers and the makers' packages call them, and ours.
const ALIASES: &[(&str, &str)] = &[
    ("x_vector_only_mode", "voice_only"), ("non_streaming_mode", "text_first"), ("cfg_value", "guidance"), ("cfg_weight", "guidance"), ("cfg_scale", "guidance"), ("guidance_scale", "guidance"), ("inference_timesteps", "steps"), ("num_step", "steps"), ("num_steps", "steps"),
    ("retry_badcase_max_times", "tries"), ("retry_badcase_ratio_threshold", "ratio"), ("subtalker_temperature", "sub_temperature"), ("subtalker_top_k", "sub_top_k"), ("subtalker_top_p", "sub_top_p"), ("layer_penalty_factor", "layer_penalty"),
    ("prompt_wav", "prompt_audio"), ("reference_wav", "ref_audio"),
];
/// What belongs to a request itself, not to its `speak` node.
const OWN: &[&str] = &["model", "input", "response_format", "stream_format", "stream", "async", "precision", "loras", "prompt_audio", "prompt_text", "task_type"];
/// A voice of `voices`.
const OF_A_VOICE: &[&str] = &["name", "voice", "instructions", "ref_audio", "ref_text", "codes", "language", "prompt_audio", "prompt_text"];

/// A request: its fields by our names, those left out not there.
#[derive(Clone, Debug)]
pub struct Request(Map<String, Value>);

impl Request {
    pub fn of(body: Value) -> Result<Self> {
        let Value::Object(m) = body else { bail!("a request is an object") };
        let mut out = Map::new();
        for (k, v) in m {
            if v.is_null() {
                continue;
            }
            let name = ALIASES.iter().find(|a| a.0 == k).map_or(k.as_str(), |a| a.1);
            // (vLLM counts frames of Qwen3-TTS)
            let (name, v) = if name == "max_new_tokens" { ("max_seconds", json!(v.as_f64().ok_or_else(|| anyhow!("{k} is a number"))? / 12.5)) } else { (name, v) };
            let known = OWN.contains(&name) || COMMON.contains(&name) || [speech_omni::TAKES, speech_qwen::TAKES, speech_vox::TAKES, speech_fish::TAKES, speech_fish::ASKED, speech_chatter::TAKES].iter().any(|t| t.contains(&name));
            if !known {
                bail!("unknown field {k:?}");
            }
            out.insert(name.to_owned(), v);
        }
        let r = Request(out);
        // (OpenAI's clients name a voice of an account's as {"id": ..})
        let r = match r.0.get("voice").and_then(|v| v.get("id").or_else(|| v.get("name"))).cloned() {
            Some(v) => Request(r.0.into_iter().map(|(k, o)| if k == "voice" { (k, v.clone()) } else { (k, o) }).collect()),
            None => r,
        };
        for k in ["model", "input", "voice", "instructions", "language", "response_format", "stream_format", "prompt_text"] {
            if r.0.get(k).is_some_and(|v| !v.is_string()) {
                bail!("{k} is a text");
            }
        }
        for k in ["stream", "async"] {
            if r.0.get(k).is_some_and(|v| !v.is_boolean()) {
                bail!("{k} is true or false");
            }
        }
        Ok(r)
    }

    fn text(&self, k: &str) -> &str {
        self.0.get(k).and_then(Value::as_str).unwrap_or("")
    }
    fn on(&self, k: &str) -> bool {
        self.0.get(k).and_then(Value::as_bool).unwrap_or(false)
    }

    /// Whether it wants its sound as it is made: as events, or, of samples without a head, as the answer's body.
    fn as_made(&self) -> bool {
        match self.text("stream_format") {
            "sse" => true,
            "audio" => self.text("response_format") == "pcm",
            _ => false,
        }
    }
}

/// Recordings and their words: one, or a list of one voice's.
fn recordings(m: &Map<String, Value>, sound: &str, words: &str) -> Result<Vec<(Value, String)>> {
    let list = |k: &str| match m.get(k) {
        Some(Value::Array(a)) => a.clone(),
        Some(Value::Null) | None => Vec::new(),
        Some(v) => vec![v.clone()],
    };
    let (sounds, said) = (list(sound), list(words));
    if sounds.iter().chain(&said).any(|v| !v.is_string()) {
        bail!("{sound} and {words} are texts (a recording in base64, or a data URL), or lists of them");
    }
    if sounds.is_empty() && said.iter().any(|w| !w.as_str().unwrap_or("").trim().is_empty()) {
        bail!("{words} goes with {sound}: the words said in a recording");
    }
    if said.len() > 1 && said.len() != sounds.len() {
        bail!("{sound} has {} recordings, {words} the words of {}", sounds.len(), said.len());
    }
    Ok(sounds.into_iter().enumerate().map(|(k, s)| (s, said.get(k).and_then(Value::as_str).unwrap_or("").to_owned())).collect())
}

/// The nodes of a graph while it is written.
struct Nodes(Map<String, Value>);

impl Nodes {
    fn put(&mut self, id: &str, ty: &str, inputs: Value) -> Value {
        self.0.insert(id.to_owned(), json!({"type": ty, "inputs": inputs}));
        json!([id, 0])
    }
    /// A voice of a request.
    fn voice(&mut self, k: usize, v: &Map<String, Value>) -> Result<Value> {
        let mut of = Map::new();
        for key in ["name", "voice", "instructions", "language"] {
            if let Some(s) = v.get(key).filter(|s| !s.is_null()) {
                of.insert(key.into(), json!(s.as_str().ok_or_else(|| anyhow!("{key} is a text"))?));
            }
        }
        // (a recording a model made codes of: they are taken in its place)
        let mut v = v.clone();
        if let Some(c) = v.remove("codes").filter(|c| !c.is_null()) {
            of.insert("codes".into(), json!(speech_fish::pack(&speech_fish::codes(&c)?)));
            of.insert("ref_text".into(), v.remove("ref_text").unwrap_or(json!("")));
        }
        for (sound, words) in [("ref_audio", "ref_text"), ("prompt_audio", "prompt_text")] {
            let l = recordings(&v, sound, words)?;
            if l.is_empty() {
                continue;
            }
            let (data, said): (Vec<Value>, Vec<String>) = l.into_iter().unzip();
            of.insert(if sound == "ref_audio" { "audio" } else { sound }.into(), self.put(&format!("a{k}{}", &sound[..1]), "media", json!({"data": data})));
            of.insert(words.into(), self.put(&format!("w{k}{}", &sound[..1]), "text", json!({"value": said})));
        }
        Ok(self.put(&format!("v{k}"), "voice", Value::Object(of)))
    }
}

/// The voices of a request: `voices`, or one with what a plain request has no place for (several recordings, one to go on from). Empty: its own fields say it.
fn voices_of(r: &Request) -> Result<Vec<Map<String, Value>>> {
    if let Some(v) = r.0.get("voices") {
        let l = v.as_array().filter(|l| !l.is_empty() && l.len() <= 32).ok_or_else(|| anyhow!("voices is a list of 1 to 32 voices"))?;
        if ["voice", "ref_audio", "ref_text", "prompt_audio", "prompt_text"].iter().any(|k| r.0.contains_key(*k)) {
            bail!("voice, ref_audio and the like belong into the voices");
        }
        return l.iter().map(|v| {
            let m = match v {
                // (a name alone: a voice of the model's, or one kept, called so in the text too)
                Value::String(s) => Map::from_iter([("name".to_owned(), json!(s)), ("voice".to_owned(), json!(s))]),
                Value::Object(m) => m.clone(),
                _ => bail!("a voice is a name or an object of {}", OF_A_VOICE.join(", ")),
            };
            match m.keys().find(|k| !OF_A_VOICE.contains(&k.as_str())) {
                Some(k) => bail!("a voice has no {k:?}: {}", OF_A_VOICE.join(", ")),
                None => Ok(m),
            }
        }).collect();
    }
    if r.0.contains_key("prompt_audio") || r.0.contains_key("prompt_text") || r.0.get("ref_audio").is_some_and(Value::is_array) {
        return Ok(vec![r.0.iter().filter(|(k, _)| OF_A_VOICE.contains(&k.as_str())).map(|(k, v)| (k.clone(), v.clone())).collect()]);
    }
    Ok(Vec::new())
}

/// The graph a request stands for; `family`: its model's.
pub fn graph_of(r: &Request, family: &str) -> Result<Prompt> {
    if !models::by_name(r.text("model")) {
        bail!("name a model of the {KIND} folder, as GET /v1/audio/models lists it");
    }
    if r.text("input").trim().is_empty() {
        bail!("no input: the text to say");
    }
    let format_ = answer(r)?;
    let mut nodes = Nodes(Map::new());
    let precision = match r.0.get("precision") {
        Some(p) if p.get("speech").is_some() => p.clone(),
        Some(p) => json!({"speech": p}),
        None => Value::Null,
    };
    let model = nodes.put("m", "load-speech", json!({"model": r.text("model"), "precision": precision, "loras": r.0.get("loras")}));
    let mut of = options(r, family)?;
    of.insert("model".into(), model);
    of.insert("text".into(), r.0["input"].clone());
    let voices = voices_of(r)?;
    if voices.is_empty() {
        plain(r, family, &mut of)?;
        if let Some((sound, said)) = recordings(&r.0, "ref_audio", "ref_text")?.pop() {
            of.insert("audio".into(), nodes.put("v", "media", json!({"data": sound})));
            of.insert("ref_text".into(), json!(said));
        }
    }
    for (k, v) in voices.iter().enumerate() {
        if family != speech_fish::FAMILY && !family.is_empty() && v.contains_key("codes") {
            bail!("{} hears no codes: those are Drama 3's", called(family));
        }
        of.insert(format!("voice_{}", k + 1), nodes.voice(k + 1, v)?);
    }
    speech_fish::asked(&r.0, &mut |id, data| nodes.put(id, "media", json!({"data": data})), &mut of)?;
    let sound = nodes.put("s", "speak", Value::Object(of));
    nodes.put("f", "sound-file", json!({"sound": sound, "format": format_}));
    Ok(serde_json::from_value(json!({"nodes": nodes.0, "outputs": [["f", 0]]}))?)
}

/// The format of a request's file.
fn answer(r: &Request) -> Result<&str> {
    if !["", "audio", "sse"].contains(&r.text("stream_format")) {
        bail!("unknown stream_format {:?}: audio or sse", r.text("stream_format"));
    }
    let f = r.text("response_format");
    if r.text("stream_format") == "sse" && !["", "pcm"].contains(&f) {
        bail!("sound sent as it is made is pcm: 16 bits, one channel");
    }
    // (sound sent as it is made: the job's file is a WAV, what is sent its samples)
    let f = if r.as_made() { "wav" } else if f.is_empty() { "mp3" } else { f };
    if format(f).is_none() {
        bail!("unknown response_format {f:?}: mp3, opus, aac, flac, wav or pcm");
    }
    Ok(f)
}

/// The options of a `speak` node: those of the request this model takes.
fn options(r: &Request, family: &str) -> Result<Map<String, Value>> {
    let mut of = Map::new();
    let own = takes(family);
    for (k, v) in &r.0 {
        let k = k.as_str();
        if OWN.contains(&k) || ["voice", "instructions", "ref_audio", "ref_text", "voices", "language"].contains(&k) || family == speech_fish::FAMILY && speech_fish::ASKED.contains(&k) {
            continue;
        }
        if !COMMON.contains(&k) && !own.contains(&k) {
            // (a model that is not there is the node's to tell)
            if family.is_empty() {
                continue;
            }
            bail!("{} takes no {k}{}", called(family), if own.is_empty() { String::new() } else { format!("; it takes {}", own.join(", ")) });
        }
        of.insert(k.to_owned(), v.clone());
    }
    if let Some(l) = r.0.get("language").filter(|l| !["", "auto"].contains(&l.as_str().unwrap_or("").trim().to_lowercase().as_str())) {
        // (VoxCPM reads the language off the text: what it is told serves the numbers written out alone)
        if family == speech_omni::FAMILY {
            words::language(l.as_str().unwrap_or(""))?;
        }
        of.insert("language".into(), l.clone());
    }
    of.entry("seed").or_insert_with(|| json!(rand::random::<u32>()));
    if r.as_made() {
        of.insert("stream".into(), json!(1));
    }
    Ok(of)
}

/// The voice of a request that has one, in its own fields.
fn plain(r: &Request, family: &str, of: &mut Map<String, Value>) -> Result<()> {
    let auto = |s: &str| if s.trim().eq_ignore_ascii_case("auto") { String::new() } else { s.trim().to_owned() };
    of.insert("voice".into(), json!(auto(r.text("voice"))));
    of.insert("instructions".into(), json!(r.text("instructions")));
    // (a voice that OmniVoice saved has its words with it)
    let saved = |v: &Value| v.as_str().and_then(|s| crate::jobs::decode_b64(s).ok()).is_some_and(|b| crate::saved_voice::is(&b));
    if family == speech_omni::FAMILY && r.0.get("ref_audio").is_some_and(|a| !saved(a)) && r.0.get("ref_text").is_none_or(|w| w.as_str().unwrap_or("").trim().is_empty()) {
        bail!("ref_audio and ref_text go together: a recording, and the words said in it");
    }
    Ok(())
}

/// A job's first file once it is done.
async fn finished(app: &App, id: &str, mut rx: tokio::sync::broadcast::Receiver<Value>) -> ApiResult<Arc<Output>> {
    loop {
        match rx.recv().await {
            Ok(ev) => match ev["event"].as_str() {
                Some("done") => break,
                Some("error") => return Err(err(StatusCode::INTERNAL_SERVER_ERROR, ev["message"].as_str().unwrap_or("error"))),
                Some("cancelled") => return Err(err(StatusCode::CONFLICT, "cancelled")),
                _ => {}
            },
            Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
            Err(_) => return Err(err(StatusCode::INTERNAL_SERVER_ERROR, "job vanished")),
        }
    }
    let o = app.jobs.lock().unwrap().get(id).and_then(|j| j.files.first().cloned());
    o.ok_or_else(|| err(StatusCode::INTERNAL_SERVER_ERROR, "nothing was made"))
}

/// The model's family of a request (""; it is not there).
async fn family_of(app: &Arc<App>, r: &Request) -> &'static str {
    let (dirs, name) = (app.inst().dirs(), r.text("model").to_owned());
    tokio::task::spawn_blocking(move || named(&dirs, if models::by_name(&name) { &name } else { "" }).and_then(|path| speaks(&dirs, &SpeechModel { path, ..SpeechModel::default() })).map_or("", |m| m.1)).await.unwrap_or("")
}

/// Whether a request can be answered by the model it names: the model's family, or what is wrong with it.
pub(crate) async fn fits(app: &Arc<App>, body: Value) -> Result<&'static str> {
    let r = Request::of(body)?;
    let family = family_of(app, &r).await;
    if family.is_empty() {
        bail!("no speech model {:?}", r.text("model"));
    }
    graph_of(&r, family).map(|_| family)
}

/// A request as a job under way: its number, and what happens to it.
pub(crate) async fn begin(app: &Arc<App>, body: Value) -> Result<(String, tokio::sync::broadcast::Receiver<Value>)> {
    let r = Request::of(body)?;
    let p = graph_of(&r, family_of(app, &r).await)?;
    room_for(app, 1).map_err(|_| anyhow!("too many jobs wait already"))?;
    let (id, rx) = app.new_job("speech");
    app.queue.push(vec![(id.clone(), crate::queue::Work::Graph(p))]);
    Ok((id, rx))
}

async fn create(State(app): State<Arc<App>>, Json(body): Json<Value>) -> ApiResult<Response> {
    let bad = |e: anyhow::Error| err(StatusCode::BAD_REQUEST, format!("{e:#}"));
    let r = Request::of(body).map_err(bad)?;
    // (which model it is says what a request may ask for; one that is not there is the node's to tell)
    let family = family_of(&app, &r).await;
    let p = graph_of(&r, family).map_err(bad)?;
    room_for(&app, 1)?;
    let (id, rx) = app.new_job("speech");
    app.queue.push(vec![(id.clone(), crate::queue::Work::Graph(p))]);
    if r.on("async") {
        return Ok((StatusCode::ACCEPTED, Json(json!({"id": id, "object": "speech", "status": "queued"}))).into_response());
    }
    if r.on("stream") {
        return Ok(crate::api::sse_for(&app, &id).into_response());
    }
    if r.as_made() {
        return Ok(spoken(app, id, rx, r.text("stream_format") == "sse"));
    }
    let o = finished(&app, &id, rx).await?;
    let head = [
        (header::CONTENT_TYPE, o.mime.to_owned()),
        (header::HeaderName::from_static("x-audio-sample-rate"), o.params["sample_rate"].to_string()),
        (header::HeaderName::from_static("x-audio-channels"), "1".to_owned()),
        (header::HeaderName::from_static("x-audio-duration-seconds"), format!("{:.3}", o.params["seconds"].as_f64().unwrap_or(0.0))),
    ];
    Ok((head, axum::body::Body::from(o.bytes.clone())).into_response())
}

// ---- a recording in another voice

/// The graph of a recording said anew.
fn changed(r: &Map<String, Value>) -> Result<Prompt> {
    if let Some(k) = r.keys().find(|k| !["model", "source", "ref_audio", "voice", "steps", "seed", "denoise", "response_format"].contains(&k.as_str())) {
        bail!("unknown field {k:?}: model, source, ref_audio or voice, steps, seed, denoise, response_format");
    }
    let text = |k: &str| r.get(k).and_then(Value::as_str).unwrap_or("");
    if !models::by_name(text("model")) {
        bail!("name a model of the {KIND} folder, as GET /v1/audio/models lists it");
    }
    if text("source").is_empty() {
        bail!("no source: the recording to say anew, as base64 or a data URL");
    }
    let format_ = if text("response_format").is_empty() { "mp3" } else { text("response_format") };
    if !known_format(format_) {
        bail!("unknown response_format {format_:?}: mp3, opus, aac, flac, wav or pcm");
    }
    let mut nodes = Nodes(Map::new());
    let model = nodes.put("m", "load-speech", json!({"model": text("model")}));
    let source = nodes.put("v", "media", json!({"data": text("source")}));
    let mut of = json!({"model": model, "source": source, "voice": text("voice"), "seed": r.get("seed").cloned().unwrap_or_else(|| json!(rand::random::<u32>()))});
    if !text("ref_audio").is_empty() {
        of["audio"] = nodes.put("r", "media", json!({"data": text("ref_audio")}));
    }
    for k in ["steps", "denoise"] {
        if let Some(v) = r.get(k).filter(|v| !v.is_null()) {
            of[k] = v.clone();
        }
    }
    let sound = nodes.put("s", "change-voice", of);
    nodes.put("f", "sound-file", json!({"sound": sound, "format": format_}));
    Ok(serde_json::from_value(json!({"nodes": nodes.0, "outputs": [["f", 0]]}))?)
}

async fn change(State(app): State<Arc<App>>, Json(body): Json<Map<String, Value>>) -> ApiResult<Response> {
    let p = changed(&body).map_err(|e| err(StatusCode::BAD_REQUEST, format!("{e:#}")))?;
    room_for(&app, 1)?;
    let (id, rx) = app.new_job("speech");
    app.queue.push(vec![(id.clone(), crate::queue::Work::Graph(p))]);
    let o = finished(&app, &id, rx).await?;
    Ok(([(header::CONTENT_TYPE, o.mime.to_owned())], axum::body::Body::from(o.bytes.clone())).into_response())
}

// ---- many texts in one request

/// Most texts of a batch.
const MOST: usize = 64;

/// The items of a batch as requests, what the batch says itself standing for what an item does not.
fn items(body: Value) -> Result<Vec<Result<Request>>> {
    let Value::Object(mut all) = body else { bail!("a batch is an object") };
    let l = match all.remove("items") {
        Some(Value::Array(l)) if !l.is_empty() && l.len() <= MOST => l,
        _ => bail!("items is a list of 1 to {MOST} texts to say"),
    };
    if ["input", "stream", "stream_format", "async"].iter().any(|k| all.contains_key(*k)) {
        bail!("input belongs to the items; a batch comes whole: no stream, stream_format or async");
    }
    all.entry("response_format").or_insert(json!("wav"));
    Ok(l.into_iter().map(|i| {
        let i = if i.is_string() { json!({"input": i}) } else { i };
        let Value::Object(i) = i else { bail!("an item is a text or an object") };
        if ["model", "precision", "loras", "stream", "stream_format", "async"].iter().any(|k| i.contains_key(*k)) {
            bail!("model, precision and loras are the batch's, not an item's");
        }
        let mut m = all.clone();
        m.extend(i);
        Request::of(Value::Object(m))
    }).collect())
}

/// The items one `speak` node can say side by side: those that ask for the same but for their texts and voices. -> the items of each graph, in their order
fn groups(l: &[(usize, Request)]) -> Vec<Vec<usize>> {
    let same = |r: &Request| -> Option<String> {
        // (a script has voices of its own, a seed of its own is one sound's)
        if ["voices", "prompt_audio", "prompt_text", "seed", "duration"].iter().any(|k| r.0.contains_key(*k)) || r.0.get("ref_audio").is_some_and(Value::is_array) {
            return None;
        }
        let m: Map<String, Value> = r.0.iter().filter(|(k, _)| !["input", "voice", "instructions", "ref_audio", "ref_text", "language"].contains(&k.as_str())).map(|(k, v)| (k.clone(), v.clone())).collect();
        Some(format!("{} {}", r.0.contains_key("ref_audio"), Value::Object(m)))
    };
    let mut out: Vec<(Option<String>, Vec<usize>)> = Vec::new();
    for (k, r) in l {
        let s = same(r);
        match out.iter_mut().find(|g| s.is_some() && g.0 == s) {
            Some(g) => g.1.push(*k),
            None => out.push((s, vec![*k])),
        }
    }
    out.into_iter().map(|g| g.1).collect()
}

/// The graph of items that are said side by side: a voice each.
fn together(l: &[&Request], family: &str) -> Result<Prompt> {
    let mut p = graph_of(l[0], family)?;
    if l.len() == 1 {
        return Ok(p);
    }
    let mut nodes = Nodes(Map::new());
    let mut of = options(l[0], family)?;
    of.insert("model".into(), json!(["m", 0]));
    of.insert("script".into(), json!(false));
    of.insert("text".into(), nodes.put("t", "text", json!({"value": l.iter().map(|r| r.0["input"].clone()).collect::<Vec<_>>()})));
    for (k, r) in l.iter().enumerate() {
        let mut v: Map<String, Value> = r.0.iter().filter(|(k, _)| OF_A_VOICE.contains(&k.as_str())).map(|(k, v)| (k.clone(), v.clone())).collect();
        if v.get("voice").and_then(Value::as_str).is_some_and(|v| v.trim().eq_ignore_ascii_case("auto")) {
            v.remove("voice");
        }
        plain(r, family, &mut Map::new())?;
        of.insert(format!("voice_{}", k + 1), nodes.voice(k + 1, &v)?);
    }
    of.remove("language");
    nodes.put("s", "speak", Value::Object(of));
    p.nodes.remove("v");
    for (k, v) in nodes.0 {
        p.nodes.insert(k, serde_json::from_value(v)?);
    }
    Ok(p)
}

/// Several texts, all of them back in one answer, as vLLM-Omni has it.
async fn batch(State(app): State<Arc<App>>, Json(body): Json<Value>) -> ApiResult<Json<Value>> {
    use base64::Engine as _;
    let bad = |e: anyhow::Error| err(StatusCode::BAD_REQUEST, format!("{e:#}"));
    let l = items(body).map_err(bad)?;
    let total = l.len();
    let mut results: Vec<Value> = vec![Value::Null; total];
    let mut good: Vec<(usize, Request)> = Vec::new();
    let failed = |k: usize, e: String| json!({"index": k, "status": "error", "error": e});
    let mut family = None;
    for (k, r) in l.into_iter().enumerate() {
        let r = match r {
            Ok(r) => r,
            Err(e) => {
                results[k] = failed(k, format!("{e:#}"));
                continue;
            }
        };
        if family.is_none() {
            family = Some(family_of(&app, &r).await);
        }
        match graph_of(&r, family.unwrap_or("")) {
            Ok(_) => good.push((k, r)),
            Err(e) => results[k] = failed(k, format!("{e:#}")),
        }
    }
    let mut jobs = Vec::new();
    let mut work = Vec::new();
    for g in groups(&good) {
        let own: Vec<&Request> = g.iter().filter_map(|k| good.iter().find(|r| r.0 == *k).map(|r| &r.1)).collect();
        match together(&own, family.unwrap_or("")) {
            Ok(p) => {
                let (id, rx) = app.new_job("speech");
                work.push((id.clone(), crate::queue::Work::Graph(p)));
                jobs.push((g, id, rx));
            }
            Err(e) => g.iter().for_each(|k| results[*k] = failed(*k, format!("{e:#}"))),
        }
    }
    if !work.is_empty() {
        room_for(&app, work.len())?;
        app.queue.push(work);
    }
    for (g, id, rx) in jobs {
        match finished(&app, &id, rx).await {
            Ok(_) => {
                let files = app.jobs.lock().unwrap().get(&id).map(|j| j.files.clone()).unwrap_or_default();
                for (i, k) in g.iter().enumerate() {
                    results[*k] = match files.get(i) {
                        Some(o) => json!({"index": k, "status": "success", "audio_data": base64::engine::general_purpose::STANDARD.encode(&o.bytes), "media_type": o.mime, "sample_rate": o.params["sample_rate"], "duration": o.params["seconds"], "seed": o.params["seed"], "codes": o.params["codes"], "lines": o.params["lines"], "cut": o.params["cut"], "segments": o.params["segments"]}),
                        None => failed(*k, "nothing was made".into()),
                    };
                }
            }
            Err(e) => {
                g.iter().for_each(|k| results[*k] = failed(*k, e.1.clone()));
            }
        }
    }
    let ok = results.iter().filter(|r| r["status"] == "success").count();
    Ok(Json(json!({"id": format!("speech-batch-{}", uuid::Uuid::new_v4().simple()), "results": results, "total": total, "succeeded": ok, "failed": total - ok})))
}

/// The sound of a job as it is made, 16 bits, one channel, at the model's rate: events as OpenAI's API has them (`speech.audio.delta`, `speech.audio.done`; the rate beside
/// each), or the bare samples. What a slow listener missed comes out of the finished file.
fn spoken(app: Arc<App>, id: String, rx: tokio::sync::broadcast::Receiver<Value>, sse: bool) -> Response {
    use base64::Engine as _;
    use futures_util::stream;
    let b64 = base64::engine::general_purpose::STANDARD;
    let say = move |sound: &[u8], rate: u64| -> Vec<u8> {
        if sse { format!("data: {}\n\n", json!({"type": "speech.audio.delta", "audio": b64.encode(sound), "sample_rate": rate})).into_bytes() } else { sound.to_vec() }
    };
    let body = stream::unfold(Some((rx, 0usize)), move |state| {
        let (app, id, say) = (app.clone(), id.clone(), say.clone());
        async move {
            let (mut rx, sent) = state?;
            loop {
                let ev = match rx.recv().await {
                    Ok(ev) => ev,
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(_) => return Some((Err(std::io::Error::other("job vanished")), None)),
                };
                match ev["event"].as_str() {
                    Some("sound") if ev["from"].as_u64() == Some(sent as u64) => {
                        let sound = base64::engine::general_purpose::STANDARD.decode(ev["audio"].as_str().unwrap_or("")).unwrap_or_default();
                        let n = sent + sound.len() / 2;
                        return Some((Ok(say(&sound, ev["sample_rate"].as_u64().unwrap_or(0))), Some((rx, n))));
                    }
                    Some("done") => {
                        let o = app.jobs.lock().unwrap().get(&id).and_then(|j| j.files.first().cloned());
                        let mut last = Vec::new();
                        let done = json!({"type": "speech.audio.done", "duration": o.as_ref().map(|o| o.params["seconds"].clone()), "segments": o.as_ref().map(|o| o.params["segments"].clone())});
                        if let Some(o) = o.filter(|o| o.bytes.len() > 44 + sent * 2) {
                            last = say(&o.bytes[44 + sent * 2..], o.params["sample_rate"].as_u64().unwrap_or(0));
                        }
                        if sse {
                            last.extend(format!("data: {}\n\n", done).into_bytes());
                        }
                        return Some((Ok(last), None));
                    }
                    Some(e @ ("error" | "cancelled")) => {
                        let why = ev["message"].as_str().unwrap_or(e).to_owned();
                        let last = if sse { Ok(format!("data: {}\n\n", json!({"type": "error", "error": {"message": why}})).into_bytes()) } else { Err(std::io::Error::other(why)) };
                        return Some((last, None));
                    }
                    _ => {}
                }
            }
        }
    });
    ([(header::CONTENT_TYPE, if sse { "text/event-stream" } else { "audio/pcm" }), (header::CACHE_CONTROL, "no-cache")], axum::body::Body::from_stream(body)).into_response()
}

/// A finished job: its files by their numbers (at /files/{k}).
pub fn result(app: &App, id: &str) -> Value {
    let g = app.jobs.lock().unwrap();
    let Some(j) = g.get(id) else { return json!({"id": id, "object": "speech", "status": "gone"}) };
    let data: Vec<Value> = j.files.iter().enumerate().map(|(k, o)| json!({"file": k, "mime_type": o.mime, "ext": crate::jobs::ending(o.mime), "bytes": o.bytes.len(), "seconds": o.params["seconds"], "seed": o.params["seed"], "codes": o.params["codes"], "lines": o.params["lines"], "cut": o.params["cut"], "segments": o.params["segments"]})).collect();
    json!({"id": id, "object": "speech", "status": j.status, "data": data})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_float_wav_of_a_pipe_is_read() {
        let mut w = b"RIFF\xff\xff\xff\xffWAVE".to_vec();
        w.extend(b"fmt \x12\0\0\0\x03\0\x02\0");
        w.extend(48000u32.to_le_bytes());
        w.extend([0u8; 10]);
        w.extend(b"LIST\x03\0\0\0abc\0data\xff\xff\xff\xff");
        for v in [1.0f32, 0.0, 0.5, 0.25] {
            w.extend(v.to_le_bytes());
        }
        assert_eq!(floats_of_wav(&w), Some((vec![0.5, 0.375], 48000)));
        assert_eq!(floats_of_wav(b"RIFFxxxxWAVE"), None);
    }

    fn asked(v: Value, family: &str) -> Result<Prompt> {
        Request::of(v).and_then(|r| graph_of(&r, family))
    }

    #[test]
    fn a_request_is_a_graph() {
        let r = |v: Value| asked(v, "omnivoice");
        let p = r(json!({"model": "OmniVoice", "input": "Hello", "voice": "female", "instructions": "low pitch", "language": "English", "seed": 7, "precision": {"w": "int8"}, "loras": [{"name": "a", "strength": 0.5}]})).unwrap();
        assert_eq!(p.outputs, [("f".to_owned(), 0)]);
        assert_eq!((&p.nodes["m"].inputs["precision"], &p.nodes["m"].inputs["loras"]), (&json!({"speech": {"w": "int8"}}), &json!([{"name": "a", "strength": 0.5}])));
        assert_eq!(p.nodes["s"].inputs, serde_json::from_value(json!({"model": ["m", 0], "text": "Hello", "voice": "female", "instructions": "low pitch", "language": "English", "seed": 7})).unwrap());
        assert_eq!(p.nodes["f"].inputs["format"], json!("mp3"));
        let p = r(json!({"input": "Hello", "ref_audio": "AA==", "ref_text": "a", "response_format": "wav", "voice": "auto", "speed": null})).unwrap();
        assert_eq!((&p.nodes["s"].inputs["audio"], &p.nodes["s"].inputs["ref_text"], &p.nodes["s"].inputs["voice"]), (&json!(["v", 0]), &json!("a"), &json!("")));
        for (v, why) in [
            (json!({"input": " "}), "no input"),
            (json!({"input": "a", "response_format": "midi"}), "response_format"),
            (json!({"input": "a", "language": "xx-yy"}), "does not know the language"),
            (json!({"input": "a", "ref_text": "b"}), "ref_text goes with ref_audio"),
            (json!({"input": "a", "ref_audio": "AA=="}), "go together"),
            (json!({"input": "a", "model": "../x"}), "speech_models folder"),
            (json!({"input": "a", "model": "/etc/passwd"}), "speech_models folder"),
            (json!({"input": "a", "speeed": 1}), "speeed"),
            (json!({"input": 3}), "input is a text"),
            (json!({"input": "a", "temperature": 0.5}), "OmniVoice takes no temperature; it takes language, steps"),
            (json!({"input": "a", "voices": [{"voize": "b"}]}), "voize"),
            (json!({"input": "a", "voices": []}), "1 to 32"),
            (json!({"input": "a", "voices": ["b"], "voice": "c"}), "belong into the voices"),
        ] {
            let e = format!("{:#}", r(v).unwrap_err());
            assert!(e.contains(why), "{e}");
        }
    }

    #[test]
    fn requests_of_the_other_models() {
        let q = |v: Value| asked(v, speech_qwen::FAMILY);
        let no = |r: Result<Prompt>| format!("{:#}", r.unwrap_err());
        let p = q(json!({"input": "Hello", "voice": {"id": "Vivian"}, "instructions": "very happy", "language": "en", "temperature": 0.7, "seed": 3, "x_vector_only_mode": true, "max_new_tokens": 125})).unwrap();
        assert_eq!(p.nodes["s"].inputs, serde_json::from_value(json!({"model": ["m", 0], "text": "Hello", "voice": "Vivian", "instructions": "very happy", "language": "en", "temperature": 0.7, "seed": 3, "voice_only": true, "max_seconds": 10.0})).unwrap());
        // (a recording without its words is its voice alone)
        assert!(q(json!({"input": "Hello", "ref_audio": "AA=="})).is_ok_and(|p| p.nodes["s"].inputs["audio"] == json!(["v", 0])));
        assert!(no(q(json!({"input": "Hello", "steps": 8}))).contains("Qwen3-TTS takes no steps"));
        let x = |v: Value| asked(v, speech_vox::FAMILY);
        let p = x(json!({"input": "Hello", "voice": "a young woman, gentle", "seed": 3, "cfg_value": 1.5, "inference_timesteps": 4})).unwrap();
        assert_eq!(p.nodes["s"].inputs, serde_json::from_value(json!({"model": ["m", 0], "text": "Hello", "voice": "a young woman, gentle", "instructions": "", "steps": 4, "guidance": 1.5, "seed": 3})).unwrap());
        assert!(no(x(json!({"input": "Hello", "temperature": 0.7}))).contains("VoxCPM takes no temperature"));
        // a recording for the voice, another to go on from: a voice of its own
        let p = x(json!({"input": "Hello", "ref_audio": ["AA==", "BB=="], "ref_text": ["a", "b"], "prompt_audio": "CC==", "prompt_text": "c"})).unwrap();
        let (s, v) = (&p.nodes["s"].inputs, &p.nodes["v1"]);
        assert!(s["voice_1"] == json!(["v1", 0]) && s.get("audio").is_none() && v.ty == "voice");
        let made = |k: &str| p.nodes[v.inputs[k][0].as_str().unwrap()].inputs.values().next().cloned().unwrap();
        assert_eq!((made("audio"), made("ref_text"), made("prompt_audio"), made("prompt_text")), (json!(["AA==", "BB=="]), json!(["a", "b"]), json!(["CC=="]), json!(["c"])));
        assert!(no(x(json!({"input": "a", "ref_audio": ["AA==", "BB==", "CC=="], "ref_text": ["a", "b"]}))).contains("3 recordings"));
        // sound as it is made, of every model: as events, or bare samples; the job's own file is a WAV
        for family in [speech_omni::FAMILY, speech_qwen::FAMILY, speech_vox::FAMILY] {
            for v in [json!({"input": "Hello", "stream_format": "sse"}), json!({"input": "Hello", "stream_format": "audio", "response_format": "pcm"})] {
                let p = asked(v, family).unwrap();
                assert_eq!((&p.nodes["s"].inputs["stream"], &p.nodes["f"].inputs["format"]), (&json!(1), &json!("wav")));
            }
        }
        let p = x(json!({"input": "Hello", "stream_format": "audio"})).unwrap();
        assert!(p.nodes["s"].inputs.get("stream").is_none() && p.nodes["f"].inputs["format"] == json!("mp3"));
        assert!(no(x(json!({"input": "Hello", "stream_format": "sse", "response_format": "mp3"}))).contains("pcm") && no(x(json!({"input": "Hello", "stream_format": "wav"}))).contains("audio or sse"));
    }

    #[test]
    fn a_script_has_its_voices() {
        let p = asked(json!({"input": "Alice: Hi.\nBob: Hello.", "voices": ["Alice", {"name": "Bob", "voice": "male, elderly", "ref_audio": "AA==", "ref_text": "x"}]}), "omnivoice").unwrap();
        assert_eq!((&p.nodes["v1"].inputs["name"], &p.nodes["v1"].inputs["voice"], &p.nodes["v2"].inputs["voice"]), (&json!("Alice"), &json!("Alice"), &json!("male, elderly")));
        assert_eq!((&p.nodes["s"].inputs["voice_2"], p.nodes["s"].inputs.get("voice")), (&json!(["v2", 0]), None));
        let v = |n: &str| Voice { name: n.into(), language: "en".into(), ..Voice::default() };
        let h = How { normalize: true, script: true, pause: 0.25, piece: None, seed: 5, together: false, apart: false };
        let (l, s) = lines(&["Alice: It is 5.\nBob (sad): No. [pause 2]\nBob: So.[pause]".into(), "Hello.".into()], 2, &[v("Alice"), v("Bob")], &h, None).unwrap();
        assert_eq!(l.iter().map(|l| (l.text.as_str(), l.who, l.how.as_str(), l.seed)).collect::<Vec<_>>(), [("It is five.", 0, "", 5), ("No.", 1, "sad", 5 + (1 << 20)), ("So.", 1, "", 5 + (2 << 20)), ("Hello.", 1, "", 6)]);
        assert_eq!((&s[0].gaps, s[0].tail, s[1].from, &s[1].gaps), (&vec![0.0, 0.25, 2.0], 0.5, 3, &vec![0.0]));
        assert!(lines(&["[pause 3]".into()], 1, &[v("")], &h, None).unwrap_err().to_string().contains("no text"));
        // a model that says a text in one go: its lines go on from one another, unless a silence is asked for between two
        let h = How { together: true, ..h };
        let cast = [v("Alice"), v("Bob")];
        let of = |t: &str, h: &How| lines(&[t.into(), "x".into()], 2, &cast, h, None).map(|(l, s)| (l.iter().map(|l| (l.who, l.of, l.with)).collect::<Vec<_>>(), s.iter().map(|s| (s.from, s.gaps.clone(), s.tail)).collect::<Vec<_>>())).unwrap();
        assert_eq!(of("[pause 1]Alice: Hi.\nBob: Oh.[pause 2]", &h), (vec![(0, 0, false), (1, 0, true), (1, 1, false)], vec![(0, vec![1.0, 0.0], 2.0), (2, vec![0.0], 0.0)]));
        assert_eq!(of("Alice: Hi.\nBob: Oh.[pause 2]Alice: So.", &h), (vec![(0, 0, false), (1, 0, false), (0, 0, false), (1, 1, false)], vec![(0, vec![0.0, 0.25, 2.0], 0.0), (3, vec![0.0], 0.0)]));
        // ... or a sound of every line is
        let h = How { apart: true, ..h };
        assert_eq!(of("Alice: Hi.\nYou.\nBob: Oh.", &h), (vec![(0, 0, false), (0, 0, false), (1, 0, false), (1, 1, false)], vec![(0, vec![0.0], 0.0), (1, vec![0.0], 0.0), (2, vec![0.0], 0.0), (3, vec![0.0], 0.0)]));
    }

    #[test]
    fn long_texts_are_cut_at_their_sentences() {
        let text = "This is a sentence of some length, it says little. ".repeat(20);
        let secs = |t: &str| words::frames_for(t, None, 1.0) as f64 / 25.0;
        assert!(secs(&text) > 45.0);
        assert_eq!(in_pieces(&text, None, Some(10.0)), [text.clone()]);
        assert_eq!(in_pieces(&text, Some((45.0, 30.0)), Some(0.0)), [text.clone()]);
        assert_eq!(in_pieces("Short.", Some((45.0, 30.0)), None), ["Short."]);
        for (asked, most) in [(None, 30.0), (Some(12.0), 12.0)] {
            let l = in_pieces(&text, Some((45.0, 30.0)), asked);
            assert!(l.len() > 1 && l.iter().all(|t| t.ends_with("little.") && secs(t) < most * 1.3), "{:?}", l.iter().map(|t| secs(t)).collect::<Vec<_>>());
            assert_eq!(l.join(" ").split_whitespace().collect::<Vec<_>>(), text.split_whitespace().collect::<Vec<_>>());
        }
    }

    #[test]
    fn a_batch_is_said_side_by_side() {
        let l = items(json!({"model": "q", "voice": "Vivian", "items": ["One.", {"input": "Two.", "voice": "Eric"}, {"input": "Three.", "seed": 4}, {"input": "Four.", "speed": 2}, {"input": 5}, {"input": "Six.", "model": "x"}]})).unwrap();
        assert!(l[4].is_err() && l[5].is_err() && l[0].is_ok());
        let good: Vec<(usize, Request)> = l.into_iter().enumerate().filter_map(|(k, r)| Some((k, r.ok()?))).collect();
        assert_eq!(groups(&good), [vec![0, 1], vec![2], vec![3]]);
        let p = together(&[&good[0].1, &good[1].1], speech_qwen::FAMILY).unwrap();
        assert_eq!((&p.nodes["t"].inputs["value"], &p.nodes["v1"].inputs["voice"], &p.nodes["v2"].inputs["voice"], &p.nodes["f"].inputs["format"]), (&json!(["One.", "Two."]), &json!("Vivian"), &json!("Eric"), &json!("wav")));
        assert_eq!((&p.nodes["s"].inputs["text"], &p.nodes["s"].inputs["script"]), (&json!(["t", 0]), &json!(false)));
        assert!(items(json!({"items": []})).is_err() && items(json!({"items": ["a"], "stream": true})).is_err());
    }

    #[test]
    fn loras_say_whose_they_are() {
        for (k, f) in [("base_lm.layers.0.self_attn.q_proj.lora_A", "voxcpm2"), ("base_model.model.tfmr.layers.0.mlp.up_proj.lora_A.weight", "chatterbox"), ("base_model.model.code_predictor.model.layers.0.self_attn.q_proj.lora_A.weight", "qwen3_tts"), ("base_model.model.llm.layers.3.mlp.up_proj.lora_B.weight", "omnivoice"), ("layers.0.attention.qkv.lora_A.weight", ""), ("diffusion_model.blocks.0.lora_A.weight", "")] {
            assert_eq!(lora_family(&[k]), f, "{k}");
        }
    }

    #[test]
    fn models_are_found() {
        let d = std::env::temp_dir().join(format!("korat-speech-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        // (a folder's list is kept for a few seconds: every case has a home of its own)
        let put = |home: &str, rel: &str, keys: &[&str]| {
            let h: serde_json::Map<String, Value> = keys.iter().map(|k| (k.to_string(), json!({"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 0]}))).collect();
            let text = Value::Object(h).to_string();
            let p = d.join(home).join("models/speech_models").join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, [&(text.len() as u64).to_le_bytes()[..], text.as_bytes()].concat()).unwrap();
            p
        };
        let of = |home: &str, path: Option<PathBuf>| {
            let dirs = ModelDirs::under(&d.join(home));
            speaks(&dirs, &SpeechModel { path, ..SpeechModel::default() }).and_then(|m| Ok((m.0.clone(), speech_omni::paths(&dirs, &m.0)?.0))).map_err(|e| e.to_string())
        };
        let lm = ["audio_embeddings.weight", "audio_heads.weight", "llm.embed_tokens.weight"];
        let codec = ["quantizer.quantizers.0.codebook.embed", "fc2.weight", "semantic_model.encoder.layer_norm.weight"];
        assert!(of("empty", None).err().unwrap().contains("no model that speaks in the speech_models folder"));
        assert!(of("bare", Some(put("bare", "a.safetensors", &lm))).err().unwrap().contains("tokenizer.json"));
        let m = put("one", "OmniVoice/model.safetensors", &lm);
        std::fs::write(m.with_file_name("tokenizer.json"), "{}").unwrap();
        assert!(of("bare", Some(m.clone())).err().unwrap().contains("audio_tokenizer"));
        let shared = put("one", "higgs/model.safetensors", &codec);
        assert_eq!(of("one", None).unwrap().1, shared);
        let own = put("one", "OmniVoice/audio_tokenizer/model.safetensors", &codec);
        let dirs = ModelDirs::under(&d.join("one"));
        let f = of("one", named(&dirs, "OmniVoice").unwrap()).unwrap();
        assert_eq!(f, (m, own.clone()));
        assert!(of("one", Some(own)).err().unwrap().contains("not a model that speaks"));
        assert!(named(&dirs, "nothing").is_err() && named(&dirs, "").unwrap().is_none());
        let list = crate::admin::models_json(&dirs, &[KIND.to_owned()], None);
        assert_eq!(list[KIND].as_array().unwrap().iter().filter(|e| e["role"] == "speech" && e["family_name"] == "OmniVoice").count(), 1);
        // a folder of GGUF files goes by its name too
        let g = d.join("gguf/models/speech_models/omni-gguf/base-Q8_0.gguf");
        std::fs::create_dir_all(g.parent().unwrap()).unwrap();
        let text = |s: &str| [&(s.len() as u64).to_le_bytes()[..], s.as_bytes()].concat();
        let mut b = [&b"GGUF\x03\0\0\0\x02\0\0\0\0\0\0\0\x01\0\0\0\0\0\0\0"[..], &text("general.architecture"), &8u32.to_le_bytes(), &text("omnivoice-lm")].concat();
        for (k, n) in ["audio_heads.weight", "audio_embeddings.weight"].iter().enumerate() {
            b.extend([&text(n)[..], &1u32.to_le_bytes(), &8u64.to_le_bytes(), &0u32.to_le_bytes(), &(k as u64 * 32).to_le_bytes()].concat());
        }
        b.resize(b.len().next_multiple_of(32) + 64, 0);
        std::fs::write(&g, b).unwrap();
        assert_eq!(named(&ModelDirs::under(&d.join("gguf")), "omni-gguf").unwrap(), Some(g));
        // Qwen3-TTS by its config.json, a model in two files
        let m = put("two", "qwen/tts/model.safetensors", &["talker.model.codec_embedding.weight", "talker.code_predictor.model.norm.weight"]);
        std::fs::write(m.with_file_name("config.json"), speech_qwen::tests::config("custom_voice", "1b7").to_string()).unwrap();
        put("two", "qwen/tts/speech_tokenizer/model.safetensors", &["decoder.pre_transformer.input_proj.weight", "decoder.quantizer.rvq_first.output_proj.weight"]);
        let first = put("two", "zz/model-00001-of-00002.safetensors", &lm);
        put("two", "zz/model-00002-of-00002.safetensors", &["llm.norm.weight"]);
        let dirs = ModelDirs::under(&d.join("two"));
        assert_eq!(speaks(&dirs, &SpeechModel::default()).unwrap(), (m, "qwen3_tts"));
        assert_eq!(named(&dirs, "zz").unwrap(), Some(first));
        let list = crate::admin::models_json(&dirs, &[KIND.to_owned()], None);
        let of = |n: &str| list[KIND].as_array().unwrap().iter().find(|e| e["name"] == n).cloned().unwrap_or_default();
        let t = of("qwen/tts/model.safetensors");
        assert_eq!((t["kind"].as_str(), t["can"]["told"].as_bool(), &t["can"]["voices"]), (Some("custom_voice"), Some(true), &json!(["eric", "uncle_fu", "vivian"])));
        assert_eq!(list[KIND].as_array().unwrap().len(), 3);
        let _ = std::fs::remove_dir_all(&d);
    }
}
