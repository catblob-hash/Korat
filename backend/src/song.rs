//! Songs with their score: YuE2 (M-A-P) and what people made of it. The model writes a score (ABC, two voices with chords: song/abc.rs), then the music's codes after
//! it, then the sound; every one of these can be given instead. It stands behind the nodes and the call of music.rs (`make-sound` with a YuE2 model, POST
//! /v1/audio/generations) and has nodes of its own for the score, which is a text like any other in the graph:
//!
//!   write-score {model, text, lyrics, mode, score, seed, ..} -> the score alone; with a score given: the one it goes on to from that beginning (a hum's, say)
//!   hear-score  {audio, chords, ear, mert} -> the score of a recording (SheetSage2: song/sheet.rs): what a cover is sung from
//!   edit-score  {score, chords, melody, transpose, bpm, from, bars, cut} -> a score changed as asked, the model not needed
//!
//! What the model wrote is kept (`keep`): the same song with other steps, another decoder or noise is not written again, and a song it made can be gone on from. The codes of
//! other recordings are read by a head somebody trained for it (engine/src/models/yue2_ears.h), where one is in the folders.
//! After pipeline.py and protocol.py of github multimodal-art-projection/YuE; the defaults of the grown models are their makers' (goldhub/YuE2-RS-FTW-4.6B).

pub mod abc;
mod hum;
mod sheet;
#[cfg(test)]
mod tests;

use crate::graph::{at, Ctx, Inputs, Item};
use crate::jobs::Output;
use crate::models::{self, ModelDirs};
use crate::music::MusicModel;
use crate::pcm;
use crate::prompt::Prompter;
use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

pub const YUE2: &str = "yue2";
/// Codes, and frames of latents, a second.
pub const RATE: f64 = 25.0;
const CONTEXT: usize = 24_576;
/// protocol.py's INSTRUCTIONS.
const FULL: &str = "Generate a chord-annotated ABC transcription, then generate music with codec tokens from the given conditions.";
const MELODY: &str = "Generate a melody-only ABC transcription without chord symbols, then generate music with codec tokens from the given conditions.";
const OFF: &str = "Generate music with codec tokens from the given conditions.";

// ------------------------------------------------------------------ recognising a file

/// YuE2 and its parts by their tensors' names (of a GGUF file too): role, family, kind. The names engine/src/models/yue2_file.cpp and yue2_vae.cpp know.
/// kind: "" the whole model, "tokens" a file with the half that writes alone (its other half lies beside it).
pub fn recognise(keys: &[&str], shape: &dyn Fn(&str) -> Vec<u64>) -> Option<(&'static str, &'static str, &'static str)> {
    let has = |k: &str| keys.contains(&k);
    // what hears: SheetSage2 merged with the model it changes, or its changes (LoRAs too) alone; that model; a head that reads codes
    let sheet = has("decoder.layers.0.encoder_attn.q_proj.weight") && has("layer_weight") && has("encoder_projection.weight");
    if has("dec.blk.0.cross_attn_q.weight") && has("enc.layer_w") || sheet && has("encoder.layers.0.ffn1.w_1.weight") {
        return Some(("music_ear", YUE2, "score"));
    }
    if sheet {
        return Some(("music_ear", YUE2, "score_part"));
    }
    if has("layers.0.ffn1.w_1.weight") && has("layers.0.conv_module.conv_block.3.weight") {
        return Some(("music_ear", YUE2, "mert"));
    }
    if has("inp.weight") && has("pos") && has("enc.layers.0.self_attn.in_proj_weight") && has("head.weight") {
        return Some(("music_ear", YUE2, "codes"));
    }
    // a LoRA, of either half
    if keys.iter().any(|k| k.contains("lora_") || k.contains(".lora_a")) {
        let ours = |k: &str| {
            let fused = k.contains("self_attn.qkv_proj.") || k.contains("mlp.gate_up_proj.");
            k.contains("nar_self_attn.") || k.contains("nar_mlp.") || (k.starts_with("text_encoders.model.layers.") && fused) || (k.starts_with("diffusion_model.model.layers.") && fused) || k.starts_with("adapters.model-layers-")
        };
        // (one of the token half alone, by the checkpoint's names, says no more than any Qwen3's: its width and its rows tell)
        let plain = |k: &str| k.trim_start_matches("model.").starts_with("layers.0.self_attn.k_proj.lora_");
        let width = keys.iter().filter(|k| plain(k)).map(|k| shape(k)).collect::<Vec<_>>();
        let by_shape = width.iter().any(|s| s.get(1) == Some(&2048)) && width.iter().any(|s| s.first() == Some(&1024));
        // (hum: it takes a hummed melody beside the codes)
        return (keys.iter().any(|k| ours(k)) || by_shape).then_some(("lora", YUE2, if keys.iter().any(|k| k.contains("hum_proj.")) { "hum" } else { "" }));
    }
    let whole = ["model.layers.0.nar_self_attn.q_proj.weight", "model_weights/model.layers.0.nar_self_attn.q_proj.weight", "blk.0.nar_attn_q.weight"].iter().any(|k| has(k))
        || (has("text_encoders.model.layers.0.self_attn.qkv_proj.weight") && has("model.diffusion_model.vae2llm.weight"));
    if whole {
        return Some(("music", YUE2, ""));
    }
    if has("a.gen.nar.inp.weight") {
        return Some(("music_part", YUE2, "sound"));
    }
    // (a Qwen3 with YuE2's vocabulary)
    if has("blk.0.attn_q_norm.weight") && matches!(shape("token_embd.weight")[..], [184_704, 2048]) {
        return Some(("music", YUE2, "tokens"));
    }
    // its decoder has six blocks (ACE-Step's of the same kind five)
    let decoder = ["decoder.layers.6.layers.0.beta", "decoder.block.5.snake1.beta", "vae_weights/decoder.layers.6.layers.0.beta", "dec.blk.5.snake_pre.beta", "blocks.5.snake1.beta"];
    if decoder.iter().any(|k| has(k)) {
        // (goldhub's D256 reads a wider latent, which another file makes)
        let wide = ["conv1.parametrizations.weight.original1", "decoder.conv1.weight_v", "dec.conv_in.weight"].iter().any(|k| shape(k).get(1) == Some(&128));
        return Some(("music_vae", YUE2, if wide { "wide" } else if keys.iter().any(|k| k.starts_with("enc")) { "" } else { "decoder" }));
    }
    if has("inp.weight") && has("skip.weight") && has("up.1.weight") && has("a.5.c1.weight") {
        return Some(("music_part", YUE2, "widener"));
    }
    None
}

/// Layers of a checkpoint (28 as published; more: a grown one).
fn layers(path: &Path) -> usize {
    let names: Vec<String> = if models::is_gguf(path) { models::gguf(path).map(|g| g.tensors.iter().map(|t| t.name.clone()).collect()).unwrap_or_default() } else { models::header_keys(path).unwrap_or_default() };
    let n = |k: &str| k.split_once("layers.").or(k.split_once("blk.")).and_then(|(_, r)| r.split('.').next()?.parse::<usize>().ok());
    names.iter().filter(|k| k.contains("attn")).filter_map(|k| n(k)).max().map_or(0, |n| n + 1)
}

/// How a model writes and sounds when nobody says otherwise.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Way {
    /// of the score, of the codes: temperature, top_p, top_k, repetition, over so many tokens, at least so many, at most
    pub score: (f64, f64, u64, f64, u64, u64, u64),
    pub codes: (f64, f64, u64, f64, u64, u64, u64),
    pub guidance: f64,
    pub words: f64,
    pub steps: u64,
    pub solver: &'static str,
}
/// yue2_generation_config.json; without a score the makers guide by 1.01.
const MAKERS: Way = Way { score: (0.7, 0.9, 30, 1.005, 100, 32, 4096), codes: (1.0, 0.95, 100, 1.2, 50, 200, 9000), guidance: 1.0, words: 1.0, steps: 32, solver: "midpoint" };
/// INTEGRATION.md of goldhub/YuE2-RS-FTW-4.6B ("the sampling we recommend").
const GROWN: Way = Way { score: (0.98, 0.95, 50, 1.005, 100, 200, 6144), codes: (0.92, 0.95, 100, 1.3, 100, 750, 12_000), guidance: 2.4, words: 1.6, steps: 48, solver: "ab2" };
pub fn way(layers: usize) -> Way {
    if layers > 28 { GROWN } else { MAKERS }
}

/// What it takes beside a prompt, a seed, steps, guidance, seconds and takes: names of `make-sound`'s inputs, which show where they stand here.
pub const TAKES: &[&str] = &["lyrics", "score", "source", "hum", "mode", "lyrics_guidance", "solver", "temperature", "top_p", "top_k", "repetition", "score_temperature", "score_top_p", "score_top_k", "score_repetition", "hum_at", "hum_guidance", "start", "more"];

/// ... in a listing.
pub fn can(path: &Path) -> Value {
    let w = way(layers(path));
    json!({"makes": ["music"], "takes": TAKES, "lyrics": true, "tasks": ["text", "cover", "continue", "render"], "sings": true, "scores": true, "least": 1.0, "most": 480.0, "seconds": w.codes.6 as f64 / RATE, "steps": w.steps, "guidance": w.guidance, "lyrics_guidance": w.words,
        "solver": w.solver, "solvers": ["midpoint", "ab2", "heun", "euler"], "modes": ["full", "melody", "off"], "strength": 0.0, "planner": false, "vae": inside(path)})
}

/// Whether the decoder is in the model's own file (ComfyUI's).
fn inside(path: &Path) -> bool {
    !models::is_gguf(path) && models::header(path).is_some_and(|h| h.contains_key("vae.decoder.layers.6.layers.0.beta"))
}

// ------------------------------------------------------------------ files

#[derive(Debug, Clone)]
pub struct Files {
    pub lm: PathBuf,
    pub sound: PathBuf,
    pub vae: PathBuf,
    /// what widens the latent, for a decoder that reads a wider one
    pub widener: Option<PathBuf>,
    /// for sounds that go in (none there: they cannot)
    pub encoder: Option<PathBuf>,
}

pub fn pick(dirs: &ModelDirs, m: &MusicModel, model: &Path) -> Result<Files> {
    let i = models::classify(model);
    let of = |role: &str, family: &str| crate::music::first(dirs, role, family, model);
    let sound = if i.kind == "tokens" {
        let dir = model.parent().unwrap_or(Path::new(""));
        let beside = crate::packed::list(dir).into_iter().find(|p| { let c = models::classify(p); (c.role, c.family, c.kind) == ("music_part", YUE2, "sound") });
        beside.ok_or_else(|| anyhow!("{} is the half of YuE2 that writes: the file with the other half (mmproj-...gguf) belongs beside it", model.display()))?
    } else {
        model.to_owned()
    };
    let vae = match &m.vae {
        Some(p) if { let c = models::classify(p); (c.role, c.family) == ("music_vae", YUE2) } => p.clone(),
        Some(p) if inside(p) => p.clone(),
        Some(p) => bail!("{} is no decoder of YuE2's sound: that is YuE2-Vae", p.display()),
        None if inside(model) || i.kind == "tokens" => if i.kind == "tokens" { sound.clone() } else { model.to_owned() },
        None => crate::music::first_that(dirs, "music_vae", model, &|i| i.role == "music_vae" && i.family == YUE2 && i.kind != "wide").or_else(|| of("music_vae", YUE2)).ok_or_else(|| anyhow!("YuE2 needs its decoder (huggingface.co/m-a-p/YuE2-Vae) in the {} folder", crate::music::KIND))?,
    };
    let widener = if models::classify(&vae).kind == "wide" {
        let w = crate::music::first_that(dirs, "music_part", &vae, &|i| i.family == YUE2 && i.kind == "widener");
        Some(w.ok_or_else(|| anyhow!("{} needs the file that widens the latent (YuE2-VAE-RS-U1) beside it", vae.display()))?)
    } else {
        None
    };
    let whole = |p: &PathBuf| inside(p) || { let c = models::classify(p); (c.role, c.family, c.kind) == ("music_vae", YUE2, "") };
    let encoder = Some(vae.clone()).filter(whole).or_else(|| Some(model.to_owned()).filter(whole)).or_else(|| of("music_vae", YUE2).filter(whole));
    Ok(Files { lm: model.to_owned(), sound, vae, widener, encoder })
}

/// What hears a score (SheetSage2) or codes; and MERT-v2-FullSong where that is a file of its own.
#[derive(Debug, Clone)]
struct Ear {
    model: PathBuf,
    mert: Option<PathBuf>,
}
fn ear(dirs: &ModelDirs, codes: bool, named: Option<PathBuf>) -> Result<Option<Ear>> {
    let kind = |p: &Path| { let i = models::classify(p); if i.role == "music_ear" { i.kind } else { "" } };
    let of = |k: &str, by: &Path| crate::music::first_that(dirs, "music_ear", by, &|i| i.role == "music_ear" && i.kind == k);
    let none = Path::new("");
    let model = match named {
        Some(p) if if codes { kind(&p) == "codes" } else { kind(&p).starts_with("score") } => p,
        Some(p) => bail!("{} is not {}", p.display(), if codes { "a model that reads YuE2's codes" } else { "SheetSage2" }),
        None => match if codes { of("codes", none) } else { of("score", none).or_else(|| of("score_part", none)) } { Some(p) => p, None => return Ok(None) },
    };
    let mert = if kind(&model) == "score" { None } else { Some(of("mert", &model).ok_or_else(|| anyhow!("{} needs MERT-v2-FullSong (huggingface.co/m-a-p/MERT-v2-FullSong) in the {} folder", model.display(), crate::music::KIND))?) };
    Ok(Some(Ear { model, mert }))
}

// ------------------------------------------------------------------ tokens

/// The text's own tokens, special ones read as text (tokenization_yue2.py: encode_ordinary over Qwen's ranks, which are those of the tokenizer that comes with
/// the program).
pub fn words(shipped: &Path) -> Result<tokenizers::Tokenizer> {
    let mut j: Value = serde_json::from_slice(&std::fs::read(shipped).with_context(|| format!("the tokenizer {}", shipped.display()))?)?;
    j["added_tokens"] = json!([]);
    tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&j)?).map_err(|e| anyhow!("the tokenizer {}: {e}", shipped.display()))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mode {
    Full,
    Melody,
    Off,
}
impl Mode {
    fn name(self) -> &'static str {
        match self { Mode::Full => "full", Mode::Melody => "melody", Mode::Off => "off" }
    }
    fn told(self) -> &'static str {
        match self { Mode::Full => FULL, Mode::Melody => MELODY, Mode::Off => OFF }
    }
    /// As asked; else what a given score is (one with chords, or a melody alone), else with chords.
    fn of(asked: &str, score: &str) -> Result<Mode> {
        let chords = score.lines().any(|l| !l.starts_with("V:") && l.contains('"'));
        Ok(match asked {
            "" | "auto" => if score.trim().is_empty() || chords { Mode::Full } else { Mode::Melody },
            "full" => Mode::Full,
            "melody" => Mode::Melody,
            "off" => Mode::Off,
            m => bail!("unknown mode {m:?}: full, melody or off"),
        })
    }
}

/// SongRequest.text() of protocol.py.
pub fn prompt(mode: Mode, style: &str, lyrics: &str) -> String {
    format!("{}\n[Tags]\n{style}\n[Lyrics]\n{lyrics}\n", mode.told())
}

// ------------------------------------------------------------------ what was written

/// A song as the model wrote it.
#[derive(Clone, Debug, Default)]
pub struct Written {
    pub score: Vec<u32>,
    pub codes: Vec<u32>,
    pub score_ended: bool,
    pub codes_ended: bool,
    /// what it was made from
    pub mode: String,
    pub style: String,
    pub lyrics: String,
}
type Shelf = Mutex<Vec<(String, Arc<Written>)>>;
fn shelf() -> &'static Shelf {
    static S: OnceLock<Shelf> = OnceLock::new();
    S.get_or_init(Default::default)
}
fn kept(key: &str) -> Option<Arc<Written>> {
    let mut s = shelf().lock().unwrap();
    let i = s.iter().position(|e| e.0 == key)?;
    let e = s.remove(i);
    s.push(e.clone());
    Some(e.1)
}
/// ... of a sound made here, also before the program was started last: a small file each in the home's `songs`.
fn made(name: &str) -> Option<Arc<Written>> {
    kept(name).or_else(|| {
        let j: Value = serde_json::from_slice(&std::fs::read(songs().join(format!("{name}.json"))).ok()?).ok()?;
        let of = |k: &str| -> Vec<u32> { j[k].as_array().into_iter().flatten().filter_map(|x| x.as_u64().map(|x| x as u32)).collect() };
        let word = |k: &str| j[k].as_str().unwrap_or_default().to_owned();
        let w = Arc::new(Written { score: of("score"), codes: of("codes"), score_ended: true, codes_ended: j["ended"].as_bool().unwrap_or(true), mode: word("mode"), style: word("style"), lyrics: word("lyrics") });
        (!w.codes.is_empty()).then_some(w)
    })
}
pub(crate) fn songs() -> PathBuf {
    crate::home::home().join("songs")
}
fn keep_made(name: &str, w: &Arc<Written>) {
    keep(name.to_owned(), w.clone());
    let d = songs();
    let put = || -> Result<()> {
        std::fs::create_dir_all(&d)?;
        std::fs::write(d.join(format!("{name}.json")), serde_json::to_vec(&json!({"score": w.score, "codes": w.codes, "ended": w.codes_ended, "mode": w.mode, "style": w.style, "lyrics": w.lyrics}))?)?;
        // (the 1000 newest stay)
        let mut all: Vec<_> = std::fs::read_dir(&d)?.flatten().filter(|f| f.file_name().to_string_lossy().starts_with("sound-")).filter_map(|f| Some((f.metadata().ok()?.modified().ok()?, f.path()))).collect();
        all.sort();
        for (_, p) in all.iter().take(all.len().saturating_sub(1000)) {
            let _ = std::fs::remove_file(p);
        }
        Ok(())
    };
    if let Err(e) = put() {
        tracing::warn!("a song's codes were not kept: {e:#}");
    }
}
fn keep(key: String, w: Arc<Written>) {
    let mut s = shelf().lock().unwrap();
    s.retain(|e| e.0 != key);
    s.push((key, w));
    let n = s.len();
    if n > 128 {
        s.drain(..n - 128);
    }
}
/// A name of a text that stays the same with every version of the program (FNV-1a).
pub(crate) fn name_hash(s: &str) -> u64 {
    s.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
}
/// The name a sound goes by here: its first channel in the 16 bits it leaves in (a WAV and a FLAC of it have the same).
pub(crate) fn sound_key(left: impl ExactSizeIterator<Item = i16>) -> String {
    // (FNV-1a: the names are on the disk, so they have to be the same with every version of the program)
    let one = |h: u64, b: u8| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
    let h = (left.len() as u64).to_le_bytes().into_iter().fold(0xcbf2_9ce4_8422_2325, one);
    let h = left.fold(h, |h, v| v.to_le_bytes().into_iter().fold(h, one));
    format!("sound-{:016x}", h)
}
/// ... of one that was read (a 16-bit sample is v / 32768 there).
pub(crate) fn read_key(left: &[f32]) -> String {
    sound_key(left.iter().map(|v| (v * 32768.0).round().clamp(-32768.0, 32767.0) as i16))
}

// ------------------------------------------------------------------ the nodes

pub fn title(ty: &str) -> Option<&'static str> {
    Some(match ty {
        "write-score" => "Write Score",
        "hear-score" => "Transcribe Score",
        "edit-score" => "Edit Score",
        _ => return None,
    })
}
pub fn required(ty: &str) -> Option<&'static [(&'static str, &'static str)]> {
    match ty {
        "write-score" => Some(&[("model", "a music model")]),
        "hear-score" => Some(&[("audio", "a sound")]),
        _ => None,
    }
}

pub async fn run_node(ctx: &Ctx<'_>, ty: &str, ins: &Inputs<'_>) -> Result<Option<Vec<Vec<Item>>>> {
    Ok(Some(match ty {
        "write-score" => {
            let m = ins.one("model", "a music model", |i| if let Item::Music(m) = i { Some(m.clone()) } else { None })?;
            let (model, i) = crate::music::chosen(&ctx.app.inst().dirs(), m.path.as_deref())?;
            if i.family == crate::ace_flash::FAMILY {
                return crate::ace_flash::make(ctx, ins, &m, &model, true).await.map(Some);
            }
            if i.family != YUE2 {
                bail!("{} writes no score: YuE2 does", crate::instance::family_name(i.family));
            }
            make(ctx, ins, &m, &model, true).await?
        }
        "hear-score" => {
            let dirs = ctx.app.inst().dirs();
            let named = Some(ins.str_("ear")).filter(|n| !n.is_empty()).map(|n| crate::music::named(&dirs, "music_ear", &n)).transpose()?.flatten();
            let mut out = Vec::new();
            for it in ins.list("audio") {
                out.push(Item::Text(hear_score(ctx, &it, ins.b("chords", false), named.clone()).await?.write()?.into()));
            }
            vec![out]
        }
        "edit-score" => {
            let scores = ins.texts("score");
            if scores.iter().all(|s| s.trim().is_empty()) {
                bail!("no score");
            }
            vec![scores.iter().map(|s| Ok(Item::Text(edited(s, ins)?.into()))).collect::<Result<_>>()?]
        }
        _ => return Ok(None),
    }))
}

/// A recording as one channel at 24 kHz in a file of the job, and how many samples.
async fn heard_file(ctx: &Ctx<'_>, it: &Item, what: &str) -> Result<(PathBuf, usize)> {
    let (x, _) = crate::media::mono(&crate::speech::given(ctx, it, what).await?.0, what, 1800, Some(24_000)).await?;
    if x.len() < 24_000 {
        bail!("{what} is shorter than a second");
    }
    if x.iter().all(|v| v.abs() < 1e-6) {
        bail!("nothing is to be heard in {what}");
    }
    let p = ctx.file(&format!("{}.f32", ctx.new_id("hear")));
    let raw: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    tokio::fs::write(&p, raw).await?;
    Ok((p, x.len()))
}

/// The score of a recording, window by window (pipeline_sheetsage2.py).
pub(crate) async fn hear_score(ctx: &Ctx<'_>, it: &Item, chords: bool, named: Option<PathBuf>) -> Result<abc::Score> {
    let dirs = ctx.app.inst().dirs();
    let e = tokio::task::spawn_blocking(move || ear(&dirs, false, named)).await??;
    let e = e.ok_or_else(|| anyhow!("hearing a score takes SheetSage2 (huggingface.co/m-a-p/SheetSage2 with m-a-p/MERT-v2-FullSong, or Comfy-Org/YuE2's sheetsage2_bf16.safetensors) in the {} folder", crate::music::KIND))?;
    let (file, n) = heard_file(ctx, it, "the recording").await?;
    let duration = n as f64 / 24_000.0;
    let mut done = Vec::new();
    for w in sheet::plan(duration) {
        ctx.cancelled()?;
        let (prefix, base) = if done.is_empty() { None } else { sheet::beginning(&done, &w) }.unwrap_or((sheet::TASKS.to_vec(), 0));
        if prefix.len() + 128 >= sheet::CONTEXT {
            bail!("so much happens in this recording that its score cannot be heard in one go: give it in parts");
        }
        let at = (w.start * 24_000.0).round() as usize;
        let mut cmd = json!({"cmd": "song_hear", "what": "score", "model": e.model, "input": file, "offset": at, "samples": (n - at).min((sheet::WINDOW * 24_000.0) as usize), "prefix": prefix, "stop": w.stop, "max_length": sheet::CONTEXT});
        if let Some(m) = &e.mert {
            cmd["mert"] = json!(m);
        }
        let r = ctx.engine(cmd).await?;
        sheet::stitch(&mut done, &ids(&r["tokens"]), &w, base, duration);
    }
    let _ = tokio::fs::remove_file(&file).await;
    sheet::score(&done, duration, chords)
}

fn ids(v: &Value) -> Vec<u32> {
    v.as_array().into_iter().flatten().filter_map(|x| x.as_u64().map(|x| x as u32)).collect()
}

/// A score to go on from, its lines ended by `\n` alone. Bars of rest at its end only say where that recording stopped, and a model that reads them takes the song for
/// finished: they go, with the names of the voices that have nothing else to say.
fn open_end(score: &str) -> String {
    let silent = |line: &str| {
        let rest = line.strip_prefix('Z').and_then(|l| l.strip_suffix('|'));
        matches!(line, "" | "V: Vocal" | "V: Ins") || rest.is_some_and(|n| n.bytes().all(|b| b.is_ascii_digit()))
    };
    let lines: Vec<&str> = score.trim().lines().collect();
    let kept = lines.iter().rposition(|l| !silent(l.trim())).map_or(0, |last| last + 1);
    lines[..kept].join("\n") + "\n"
}

/// A score changed by the options of the node.
fn edited(text: &str, ins: &Inputs<'_>) -> Result<String> {
    let mut s = abc::Score::read(text)?;
    let whole = |k: &str| ins.f(k).unwrap_or(0.0).round() as i64;
    // a stretch of bars, counted from 1
    let (from, n) = (whole("from"), whole("bars"));
    if from > 0 || n > 0 {
        let a = (from.max(1) - 1) as usize;
        let b = if n > 0 { (a + n as usize).min(s.bars.len()) } else { s.bars.len() };
        s.cut(a, b, !ins.b("cut", false))?;
    }
    match ins.str_("melody").as_str() {
        "" | "both" => {}
        "vocal" => s.keep(0),
        "instrument" => s.keep(1),
        "played" => s.instrumental(),
        m => bail!("unknown melody {m:?}: both, vocal, instrument or played"),
    }
    if !ins.b("chords", true) {
        s.strip_chords();
    }
    s.transpose(whole("transpose") as i32)?;
    if let Some(b) = ins.f("bpm").filter(|b| *b != 0.0) {
        if !(20.0..=400.0).contains(&b) {
            bail!("the tempo lies between 20 and 400");
        }
        s.bpm = b.round() as u32;
    }
    s.write()
}

/// A number within its bounds (not given, or 0: `def`).
fn number(ins: &Inputs<'_>, key: &str, def: f64, lo: f64, hi: f64) -> Result<f64> {
    let v = ins.f(key).filter(|v| *v != 0.0).unwrap_or(def);
    if !(lo..=hi).contains(&v) {
        bail!("{key} lies between {lo} and {hi}");
    }
    Ok(v)
}

fn sampling(ins: &Inputs<'_>, p: &str, d: (f64, f64, u64, f64, u64, u64, u64)) -> Result<Value> {
    let k = |s: &str| format!("{p}{s}");
    // (0 is a temperature: always the likeliest; not given: the model's own)
    let t = ins.f(&k("temperature")).filter(|t| *t >= 0.0).unwrap_or(d.0);
    if t > 5.0 {
        bail!("{}temperature lies between 0 and 5", p);
    }
    Ok(json!({"temperature": t, "top_p": number(ins, &k("top_p"), d.1, 0.01, 1.0)?, "top_k": number(ins, &k("top_k"), d.2 as f64, 1.0, 32_768.0)? as u64, "penalty": number(ins, &k("repetition"), d.3, 0.5, 5.0)?,
        "window": d.4, "min_tokens": d.5, "max_tokens": d.6}))
}

/// Songs, or (score_only) their scores alone: [0] the sounds, [1] the scores.
pub async fn make(ctx: &Ctx<'_>, ins: &Inputs<'_>, m: &Arc<MusicModel>, model: &Path, score_only: bool) -> Result<Vec<Vec<Item>>> {
    let mut prec = korat_pictures::precision::Precision::default();
    prec.dit = Default::default();
    if let Some(over) = crate::graph::nested_precision(&[&m.precision]) {
        prec.overlay(&over)?;
    }
    prec.check()?;
    let inst = ctx.app.inst();
    let (dirs, shipped, m2, model2) = (inst.dirs(), inst.tokenizer_qwen3vl(), m.clone(), model.to_owned());
    let (f, w) = tokio::task::spawn_blocking(move || -> Result<_> { Ok((pick(&dirs, &m2, &model2)?, way(layers(&model2)))) }).await??;
    // ---- what is asked for
    for k in ["negative", "tracks", "language", "bpm", "key", "meter"] {
        if ins.wired(k) || !matches!(ins.str_(k).trim(), "" | "0" | "0.0") {
            bail!("YuE2 takes no {k}: it is said in the prompt{}", if matches!(k, "bpm" | "key" | "meter") { ", or stands in the score" } else { "" });
        }
    }
    if !ins.list("reference").is_empty() {
        bail!("YuE2 takes no reference sound");
    }
    let task = match ins.str_("task").as_str() {
        "" | "text" | "text2music" => "text",
        "cover" => "cover",
        "continue" if !score_only => "continue",
        "render" if !score_only => "render",
        t => bail!("YuE2 has no task {t:?}: text, cover, continue, render"),
    };
    let (mut texts, mut lyrics, mut scores) = (ins.texts("text"), ins.texts("lyrics"), ins.texts("score"));
    let source = match ins.list("source").first() {
        Some(it) if task != "text" => Some(it.clone()),
        None if task != "text" => bail!("the task {task} takes a source sound"),
        _ => None,
    };
    if let (Some(it), "cover") = (&source, task) {
        if scores.iter().any(|s| !s.trim().is_empty()) {
            bail!("a cover's score is the one heard in its source: give a score without the task cover");
        }
        // (without its chords unless they are asked for: the new style brings its own, as the makers' covers do)
        scores = vec![hear_score(ctx, it, ins.str_("mode") == "full", None).await?.write()?];
    }
    let blank = |l: &[String]| l.iter().all(|t| t.trim().is_empty());
    // a sound made here is known: what it was made from holds where nothing else is said
    let (mut heard, mut known) = (None, None);
    if let (Some(it), "continue" | "render") = (&source, task) {
        let p = crate::music::stereo(ctx, it, "the source sound", 900, 48_000, false).await?;
        known = made(&read_key(&p[0]));
        heard = Some(it);
    }
    let mut asked = ins.str_("mode");
    let mut old_score: Vec<u32> = vec![];
    if let Some(w) = &known {
        if blank(&texts) && blank(&lyrics) {
            (texts, lyrics) = (vec![w.style.clone()], vec![w.lyrics.clone()]);
        }
        if blank(&scores) && (matches!(asked.as_str(), "" | "auto") || asked == w.mode) {
            (asked, old_score) = (w.mode.clone(), w.score.clone());
        }
    }
    if blank(&texts) && blank(&lyrics) {
        bail!("no text: write the style (genre, instruments, voice, mood, tempo), and the words to sing below it");
    }
    // (a stranger's recording has no score: the model is asked as for music without one)
    if heard.is_some() && known.is_none() && blank(&scores) && matches!(asked.as_str(), "" | "auto") {
        asked = "off".into();
    }
    let mode = Mode::of(&asked, &at(&scores, 0).unwrap_or_default())?;
    if mode == Mode::Off && (score_only || !blank(&scores)) {
        bail!("a score needs the mode full or melody");
    }
    let takes = number(ins, "takes", 1.0, 1.0, 16.0)? as u64;
    let seed = ins.lit("seed").and_then(Value::as_u64).unwrap_or_else(|| ins.f("seed").unwrap_or(0.0).max(0.0) as u64);
    let seeds: Vec<u64> = (0..takes).map(|k| seed.wrapping_add(k)).collect();
    let steps = number(ins, "steps", w.steps as f64, 1.0, 200.0)? as u64;
    let guidance = number(ins, "guidance", if mode == Mode::Off && w.guidance == 1.0 { 1.01 } else { w.guidance }, 0.0, 20.0)?;
    // (the words' own follows the other where only that is said)
    let own = number(ins, "lyrics_guidance", if ins.f("guidance").is_some_and(|g| g != 0.0) || w.words == w.guidance { guidance } else { w.words }, 0.0, 20.0)?;
    let solver = match ins.str_("solver").as_str() { "" | "auto" => w.solver.to_owned(), s @ ("midpoint" | "ab2" | "heun" | "euler") => s.to_owned(), s => bail!("unknown solver {s:?}: midpoint, ab2, heun or euler") };
    let (how_score, mut how) = (sampling(ins, "score_", w.score)?, sampling(ins, "", w.codes)?);
    let seconds = ins.f("seconds").filter(|s| *s > 0.0);
    if let Some(s) = seconds {
        if !(1.0..=900.0).contains(&s) {
            bail!("{s} seconds: YuE2 makes 1 to 900");
        }
        how["max_tokens"] = json!((s * RATE).round() as u64);
        how["min_tokens"] = json!(how["min_tokens"].as_u64().unwrap_or(0).min((s * RATE) as u64));
    }
    // ---- the codes it goes on from, or sings anew
    let (mut before, mut whole): (Vec<u32>, Vec<u32>) = (vec![], vec![]);
    if let Some(it) = heard {
        let codes = if let Some(w) = &known {
            w.codes.clone()
        } else {
            let dirs = ctx.app.inst().dirs();
            let e = tokio::task::spawn_blocking(move || ear(&dirs, true, None)).await??;
            let e = e.ok_or_else(|| anyhow!("this sound was not made here. The codes of other recordings are read by a model somebody trained for it, as Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4 with m-a-p/MERT-v2-FullSong, in the {} folder", crate::music::KIND))?;
            let (file, n) = heard_file(ctx, it, "the source sound").await?;
            let r = ctx.engine(json!({"cmd": "song_hear", "what": "codes", "model": e.model, "mert": e.mert, "input": file, "samples": n})).await?;
            let _ = tokio::fs::remove_file(&file).await;
            ids(&r["codes"])
        };
        if task == "render" {
            whole = codes;
        } else {
            let end = ins.f("start").filter(|s| *s > 0.0).map_or(codes.len(), |s| ((s * RATE) as usize).min(codes.len()));
            before = codes[..end].to_vec();
            // so many seconds more; else up to `seconds` in all
            if let Some(m) = ins.f("more").filter(|m| *m > 0.0) {
                how["max_tokens"] = json!(end as u64 + (m.min(900.0) * RATE).round() as u64);
                how["min_tokens"] = json!(end as u64);
            } else if how["max_tokens"].as_u64().unwrap_or(0) <= end as u64 {
                bail!("the source sound up to where it goes on is {:.1} s long: ask for more seconds in all", end as f64 / RATE);
            }
        }
    }
    // ---- a hum beside the codes, for a LoRA that hears one
    let mut hum = None;
    if let Some(it) = ins.list("hum").first() {
        if !m.loras.iter().any(|(p, _)| models::classify(p).kind == "hum") {
            bail!("a hum goes to a LoRA that hears one (Mothersuperior/YuE2-hum-to-song); without it: transcribe the hum's score and give that");
        }
        let p = crate::music::stereo(ctx, it, "the hum", 600, 48_000, false).await?;
        let file = ctx.file("hum.f32");
        let (to, n) = (file.clone(), p[0].len());
        tokio::task::spawn_blocking(move || -> Result<()> {
            let y: Vec<f32> = p[0].iter().zip(&p[1]).map(|(a, b)| (a + b) / 2.0).collect();
            let c = hum::carrier(&y).ok_or_else(|| anyhow!("no melody is to be heard in the hum"))?;
            Ok(std::fs::write(to, c.iter().flat_map(|v| [v.to_le_bytes(), v.to_le_bytes()].concat()).collect::<Vec<u8>>())?)
        })
        .await??;
        hum = Some(json!({"path": file, "samples": n, "at": ins.f("hum_at").unwrap_or(0.0).max(0.0), "guidance": number(ins, "hum_guidance", 1.0, 0.0, 20.0)?}));
    }
    // ---- tokens
    let app = ctx.app.clone();
    let tok: Arc<Prompter> = tokio::task::spawn_blocking(move || app.graph.of_file(&shipped.with_file_name("yue2 text"), || words(&shipped))).await??;
    let n = texts.len().max(lyrics.len()).max(scores.len());
    let loras: Vec<Value> = m.loras.iter().map(|(p, s)| json!({"path": p, "strength": s})).collect();
    let mut out = vec![vec![], vec![]];
    for k in 0..n {
        ctx.cancelled()?;
        let (style, words, score) = (at(&texts, k).unwrap_or_default(), at(&lyrics, k).unwrap_or_default(), at(&scores, k).unwrap_or_default().replace("\r\n", "\n"));
        let enc = |t: &str| tok.encode(t);
        let text = enc(&prompt(mode, style.trim(), words.trim()))?;
        let given = if score.trim().is_empty() { old_score.clone() } else { enc(&if score_only { open_end(&score) } else { score })? };
        if text.len() + given.len() + 64 > CONTEXT {
            bail!("text and score of {} tokens are more than YuE2 reads", text.len() + given.len());
        }
        let mut cmd = json!({"cmd": "song", "mode": mode.name(), "steps": steps, "solver": solver, "guidance": guidance, "words": own,
            "models": {"lm": f.lm, "sound": f.sound, "vae": f.vae}, "loras": loras,
            "precision": {"lm": prec.planner.json(), "sound": {"w": prec.dit.w, "a": prec.dit.a, "attn": prec.attn}},
            "text": text, "no_words": enc(&prompt(mode, style.trim(), ""))?, "bare": enc(mode.told())?, "score_sampling": how_score, "sampling": how});
        if let Some(w) = &f.widener {
            cmd["models"]["vae_wide"] = json!(w);
        }
        if let Some(e) = &f.encoder {
            cmd["models"]["encoder"] = json!(e);
        }
        if !given.is_empty() {
            cmd["score"] = json!({"tokens": given, "open": score_only});
        }
        if !before.is_empty() {
            cmd["before"] = json!(before);
        }
        if let Some(h) = &hum {
            cmd["hum"] = h.clone();
        }
        // what decides over score and codes; what is written already is not written again
        let asked = cmd.clone();
        let key = |s: u64, what: &str| {
            let mut c = asked.clone();
            for k in ["steps", "solver", "hum"] {
                c.as_object_mut().unwrap().remove(k);
            }
            for k in ["sound", "vae", "vae_wide", "encoder"] {
                c["models"].as_object_mut().unwrap().remove(k);
            }
            c["precision"].as_object_mut().unwrap().remove("sound");
            if what == "score" {
                for k in ["guidance", "words", "sampling", "before", "no_words", "bare"] {
                    c.as_object_mut().unwrap().remove(k);
                }
            }
            format!("{what} {s} {c}")
        };
        let mut list = Vec::new();
        for s in &seeds {
            let mut t = json!({"seed": s});
            if !whole.is_empty() {
                (t["score"], t["codes"]) = (json!(given), json!(whole));
            } else if let Some(w) = kept(&key(*s, "codes")).filter(|_| !score_only) {
                (t["score"], t["codes"]) = (json!(w.score), json!(w.codes));
            } else if let Some(w) = kept(&key(*s, "score")).filter(|_| mode != Mode::Off && (given.is_empty() || score_only)) {
                t["score"] = json!(w.score);
            }
            list.push(t);
        }
        cmd["takes"] = json!(list);
        let files: Vec<PathBuf> = (0..takes).map(|k| ctx.file(&format!("take{k}.f32"))).collect();
        if score_only {
            cmd["until"] = json!("score");
        } else {
            cmd["outputs"] = json!(files);
        }
        let done = if score_only && list.iter().all(|t| t["score"].is_array()) { json!({"takes": list}) } else { ctx.engine(cmd.clone()).await? };
        for (t, s) in seeds.iter().enumerate() {
            let r = &done["takes"][t];
            // (a take that came with its score or codes keeps what is known of how they ended)
            let known = kept(&key(*s, "codes"));
            let w = Arc::new(Written {
                score: ids(&r["score"]),
                codes: ids(&r["codes"]),
                score_ended: known.as_ref().map_or(r["score_ended"].as_bool().unwrap_or(true), |k| k.score_ended),
                codes_ended: known.as_ref().map_or(r["codes_ended"].as_bool().unwrap_or(true), |k| k.codes_ended),
                mode: mode.name().to_owned(),
                style: style.trim().to_owned(),
                lyrics: words.trim().to_owned(),
            });
            if mode != Mode::Off && (given.is_empty() || score_only) {
                keep(key(*s, "score"), Arc::new(Written { codes: vec![], ..(*w).clone() }));
            }
            let told = if mode == Mode::Off { String::new() } else { tok.decode(&w.score, false)? };
            if score_only {
                out[0].push(Item::Text(told.into()));
                continue;
            }
            if whole.is_empty() {
                keep(key(*s, "codes"), w.clone());
            }
            let samples = r["samples"].as_u64().unwrap_or(0) as usize;
            let file = files[t].clone();
            let (wav, name) = tokio::task::spawn_blocking(move || -> Result<(Vec<u8>, String)> {
                let raw = std::fs::read(&file).context("the engine's sound cannot be read")?;
                let _ = std::fs::remove_file(&file);
                let x = pcm::floats(&raw);
                if samples == 0 || x.len() != samples * 2 {
                    bail!("the engine gave {} samples, not {samples} of 2 channels", x.len());
                }
                let bits = pcm::s16(&x);
                Ok((pcm::wav_of(&x, 48_000, 2), sound_key(bits.chunks_exact(4).map(|b| i16::from_le_bytes([b[0], b[1]])))))
            })
            .await??;
            keep_made(&name, &w);
            let song = json!({"caption": style.trim(), "lyrics": words.trim(), "score": told, "mode": mode.name(), "score_ended": w.score_ended, "ended": w.codes_ended});
            let params = json!({"text": style.trim(), "song": song, "audio": true, "seconds": samples as f64 / 48_000.0, "sample_rate": 48_000, "channels": 2, "seed": s, "timings": done["timings"]});
            out[0].push(Item::File(Arc::new(Output { bytes: wav, mime: "audio/wav", width: 0, height: 0, seed: *s, params, timings: json!({}) })));
            out[1].push(Item::Text(told.into()));
        }
    }
    if score_only {
        out.pop();
    }
    Ok(out)
}

// ------------------------------------------------------------------ the API

pub fn routes() -> axum::Router<Arc<crate::state::App>> {
    axum::Router::new().route("/v1/audio/scores", axum::routing::post(scores))
}

/// A score written, heard or changed (one or several of these, in this order).
#[derive(Debug, Clone, Default, serde::Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct ScoreRequest {
    /// files of the model folders ("": the first that fit)
    pub model: String,
    pub ear: String,
    /// write: from a style and lyrics, on from the beginning `score` where there is one
    pub prompt: String,
    pub lyrics: String,
    pub mode: String,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<u32>,
    pub repetition: Option<f64>,
    pub seed: Option<u64>,
    pub n: Option<u32>,
    pub loras: Vec<Value>,
    /// hear: a recording (base64, or a data: URL)
    pub source: Option<String>,
    /// change (and check) a score
    pub score: String,
    /// both | vocal | instrument | played (the sung melody goes to the instruments)
    pub melody: String,
    pub chords: Option<bool>,
    pub transpose: Option<i32>,
    pub bpm: Option<u32>,
    /// bars from this one on (the first is 1), so many; cut: without them
    pub from: Option<u32>,
    pub bars: Option<u32>,
    pub cut: Option<bool>,
}

pub fn graph_of(r: &ScoreRequest) -> Result<crate::graph::Prompt> {
    for n in [&r.model, &r.ear].into_iter().chain(r.loras.iter().filter_map(|l| if let Value::String(s) = &l["name"] { Some(s) } else { None })) {
        if !models::by_name(n) {
            bail!("name a model of the model folders, as GET /v1/audio/generations/models lists it");
        }
    }
    let writes = !r.prompt.trim().is_empty() || !r.lyrics.trim().is_empty();
    let mut nodes = json!({});
    let mut last: Option<Value> = if r.score.trim().is_empty() { None } else { Some(json!(r.score)) };
    if let Some(a) = &r.source {
        if last.is_some() {
            bail!("a score or a source to hear one in, not both");
        }
        nodes["v"] = json!({"type": "media", "inputs": {"data": a}});
        nodes["h"] = json!({"type": "hear-score", "inputs": {"audio": ["v", 0], "chords": r.chords.unwrap_or(false), "ear": r.ear}});
        last = Some(json!(["h", 0]));
    }
    if writes {
        nodes["m"] = json!({"type": "load-music", "inputs": {"model": r.model, "loras": r.loras}});
        let mut of = json!({"model": ["m", 0], "text": r.prompt, "lyrics": r.lyrics, "mode": r.mode, "seed": r.seed.unwrap_or_else(|| u64::from(rand::random::<u32>()))});
        for (k, v) in [("score", last.clone().unwrap_or(Value::Null)), ("score_temperature", json!(r.temperature)), ("score_top_p", json!(r.top_p)), ("score_top_k", json!(r.top_k)), ("score_repetition", json!(r.repetition)), ("takes", json!(r.n))] {
            if !v.is_null() {
                of[k] = v;
            }
        }
        nodes["w"] = json!({"type": "write-score", "inputs": of});
        last = Some(json!(["w", 0]));
    }
    let Some(score) = last else { bail!("nothing to do: a prompt with lyrics to write a score for, a source to hear one in, or a score") };
    let mut of = json!({"score": score, "melody": r.melody});
    for (k, v) in [("chords", json!(r.chords)), ("transpose", json!(r.transpose)), ("bpm", json!(r.bpm)), ("from", json!(r.from)), ("bars", json!(r.bars)), ("cut", json!(r.cut))] {
        if !v.is_null() {
            of[k] = v;
        }
    }
    // (what the model wrote goes out as it wrote it, unless something is to be changed)
    let edits = !r.melody.is_empty() || r.chords.is_some() || r.transpose.is_some() || r.bpm.is_some() || r.from.is_some() || r.bars.is_some();
    let end = if edits || score.is_string() {
        nodes["e"] = json!({"type": "edit-score", "inputs": of});
        "e"
    } else if writes {
        "w"
    } else {
        "h"
    };
    Ok(serde_json::from_value(json!({"nodes": nodes, "outputs": [[end, 0]]}))?)
}

async fn scores(axum::extract::State(app): axum::extract::State<Arc<crate::state::App>>, axum::Json(body): axum::Json<Value>) -> crate::api::ApiResult<axum::Json<Value>> {
    use axum::http::StatusCode;
    let bad = |e: anyhow::Error| crate::api::err(StatusCode::BAD_REQUEST, format!("{e:#}"));
    let r: ScoreRequest = serde_json::from_value(body).map_err(|e| bad(e.into()))?;
    let p = graph_of(&r).map_err(bad)?;
    crate::api::room_for(&app, 1)?;
    let (id, mut rx) = app.new_job("music");
    app.queue.push(vec![(id.clone(), crate::queue::Work::Graph(p))]);
    let mut out = Vec::new();
    loop {
        match rx.recv().await {
            Ok(ev) => match ev["event"].as_str() {
                Some("output") => out.extend(ev["text"].as_str().map(told)),
                Some("done") => return Ok(axum::Json(json!({"id": id, "object": "list", "data": out}))),
                Some("error") => return Err(crate::api::err(StatusCode::INTERNAL_SERVER_ERROR, ev["message"].as_str().unwrap_or("error"))),
                Some("cancelled") => return Err(crate::api::err(StatusCode::CONFLICT, "cancelled")),
                _ => {}
            },
            Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
            Err(_) => return Err(crate::api::err(StatusCode::INTERNAL_SERVER_ERROR, "job vanished")),
        }
    }
}
/// A score and what stands in it.
fn told(score: &str) -> Value {
    match abc::Score::read(score) {
        Ok(s) => json!({"score": score, "bars": s.bars.len(), "bpm": s.bpm, "key": s.key_at(0), "meter": format!("{}/{}", s.bars[0].meter.0, s.bars[0].meter.1), "seconds": s.seconds(),
            "sections": s.bars.iter().enumerate().flat_map(|(i, b)| b.labels.iter().map(move |l| json!({"bar": i + 1, "name": l}))).collect::<Vec<_>>(), "chords": !s.chords.is_empty(), "notes": [s.voices[0].len(), s.voices[1].len()]}),
        Err(e) => json!({"score": score, "problem": format!("{e:#}")}),
    }
}
