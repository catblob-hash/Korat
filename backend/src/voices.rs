//! Who speaks: a voice as every speech model takes it (speech.rs), whatever makes it one: recordings with the words said in them, words that describe it, a name the
//! model has. Voices of a name of their own are kept in the folder `voices` of the speech models:
//!
//!   speech_models/voices/<name>.wav      the recording (any sound file ffmpeg reads)
//!   speech_models/voices/<name>.txt      the words said in it, if they are known
//!   speech_models/voices/<name>.pt       or a voice as OmniVoice's own code saves it (saved_voice.rs), its words in it: for OmniVoice alone
//!   speech_models/voices/<name>.json     {"voice", "instructions", "language"}: a description, how it speaks, its language; a voice may be this alone
//!
//! (The same two files ComfyUI's TTS-Audio-Suite keeps a voice as.) Nodes of the graph:
//!
//!   voice       {name, audio, ref_text, voice, instructions, language, prompt_audio, prompt_text, kept} -> a voice for a speak node; several recordings are one voice's
//!   keep-voice  {voice, name} -> kept under that name, which it gives on
//!
//! and calls of the API, as vLLM-Omni has them: GET /v1/audio/voices, POST /v1/audio/voices (multipart: name, audio_sample, ref_text, speaker_description, ..),
//! DELETE /v1/audio/voices/{name}, and the recording of one: GET /v1/audio/voices/{name}.

use crate::api::{err, ApiResult};
use crate::graph::{at, Ctx, Inputs, Item};
use crate::jobs::Output;
use crate::models::ModelDirs;
use crate::pcm;
use crate::speech::{KIND, MAX_REFERENCE};
use crate::state::App;
use anyhow::{anyhow, bail, Context, Result};
use axum::extract::{Multipart, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::Arc;

/// A recording and the words said in it ("": not known).
#[derive(Clone)]
pub struct Take {
    pub sound: Item,
    pub words: String,
}

#[derive(Clone, Default)]
pub struct Voice {
    /// what a script calls it
    pub name: String,
    /// recordings of it
    pub takes: Vec<Take>,
    /// VoxCPM2: another recording, which what is said goes on from
    pub ahead: Option<Take>,
    /// a name the model has, or words that describe it
    pub voice: String,
    /// how it speaks
    pub how: String,
    pub language: String,
    /// `voice` and `how` are what is kept of it: a model that has no use for them leaves them
    pub kept: bool,
    /// several voices put together instead, and how much of each
    pub mix: Vec<(Arc<Voice>, f32)>,
}

const SOUNDS: &[&str] = &["wav", "flac", "mp3", "ogg", "opus", "m4a", "aac", "webm", "pt"];

/// A recording to keep: samples and their rate, or OmniVoice's file as it is.
pub enum Recorded {
    Samples(Vec<f32>, u32),
    Saved(Vec<u8>),
}

/// The bytes of a sound that is a voice OmniVoice saved.
pub fn saved(sound: &Item) -> Option<Vec<u8>> {
    let b = match sound {
        Item::File(o) => o.bytes.clone(),
        Item::Media(s) => crate::jobs::decode_b64(s).ok()?,
        _ => return None,
    };
    crate::saved_voice::is(&b).then_some(b)
}

fn folders(dirs: &ModelDirs) -> Vec<PathBuf> {
    dirs.folders(KIND).into_iter().map(|d| d.join("voices")).collect()
}

/// A voice in the folder.
#[derive(Clone, Debug)]
pub struct Kept {
    pub name: String,
    pub dir: PathBuf,
    pub sound: Option<PathBuf>,
}

impl Kept {
    fn file(&self, ending: &str) -> PathBuf {
        self.dir.join(format!("{}.{ending}", self.name))
    }
    fn words(&self) -> String {
        // (TTS-Audio-Suite's own name for them first)
        let beside = ["reference.txt", "txt"].iter().find_map(|e| std::fs::read_to_string(self.file(e)).ok());
        beside.or_else(|| self.omnivoice().then(|| crate::saved_voice::read(&std::fs::read(self.sound.as_ref()?).ok()?).ok()).flatten().map(|v| v.words)).unwrap_or_default().trim().to_owned()
    }
    /// Whether it is a file OmniVoice saved: codes, nothing that can be played.
    fn omnivoice(&self) -> bool {
        self.sound.as_ref().and_then(|p| p.extension()).is_some_and(|e| e.eq_ignore_ascii_case("pt"))
    }
    fn facts(&self) -> Value {
        std::fs::read(self.file("json")).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(Value::Null)
    }
    pub fn voice(&self) -> Result<Voice> {
        let f = self.facts();
        let said = |k: &str| f[k].as_str().unwrap_or_default().to_owned();
        let mut v = Voice { name: self.name.clone(), voice: said("voice"), how: said("instructions"), language: said("language"), kept: true, ..Voice::default() };
        if let Some(p) = &self.sound {
            let bytes = std::fs::read(p).with_context(|| p.display().to_string())?;
            let sound = Item::File(Arc::new(Output { bytes, mime: "audio/wav", width: 0, height: 0, seed: 0, params: json!({"audio": true}), timings: json!({}) }));
            v.takes.push(Take { sound, words: self.words() });
        }
        Ok(v)
    }
    fn listed(&self) -> Value {
        let f = self.facts();
        let m = self.sound.as_ref().and_then(|p| std::fs::metadata(p).ok()).or_else(|| std::fs::metadata(self.file("json")).ok());
        let made = m.as_ref().and_then(|m| m.modified().ok()).and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
        let mut v = json!({"name": self.name, "created_at": made, "file_size": m.map_or(0, |m| m.len()), "recording": self.sound.is_some()});
        if self.omnivoice() {
            v["saved_by"] = json!("omnivoice");
        }
        for (k, s) in [("ref_text", self.words()), ("speaker_description", f["voice"].as_str().unwrap_or_default().into()), ("instructions", f["instructions"].as_str().unwrap_or_default().into()), ("language", f["language"].as_str().unwrap_or_default().into())] {
            if !s.is_empty() {
                v[k] = json!(s);
            }
        }
        v
    }
}

/// The voices kept, by their names, each once (the first folder's).
pub fn kept(dirs: &ModelDirs) -> Vec<Kept> {
    let mut out: Vec<Kept> = Vec::new();
    for dir in folders(dirs) {
        for p in std::fs::read_dir(&dir).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.is_file()) {
            let (Some(name), Some(end)) = (p.file_stem().and_then(|s| s.to_str()), p.extension().and_then(|s| s.to_str())) else { continue };
            let end = end.to_lowercase();
            let sound = SOUNDS.contains(&end.as_str());
            if name.starts_with('.') || !(sound || end == "json") {
                continue;
            }
            match out.iter_mut().find(|k| k.name == name) {
                Some(k) if k.dir == dir && k.sound.is_none() && sound => k.sound = Some(p),
                Some(_) => {}
                None => out.push(Kept { name: name.to_owned(), dir: dir.clone(), sound: sound.then_some(p) }),
            }
        }
    }
    out.sort_by_key(|k| k.name.to_lowercase());
    out
}

/// ... as the lists of model files have them.
pub fn listed(dirs: &ModelDirs) -> Value {
    kept(dirs).iter().map(|k| { let mut v = k.listed(); v["role"] = json!("voice"); v }).collect()
}

pub fn find(dirs: &ModelDirs, name: &str) -> Option<Kept> {
    let n = name.trim();
    let all = kept(dirs);
    all.iter().find(|k| k.name == n).or_else(|| all.iter().find(|k| k.name.to_lowercase() == n.to_lowercase())).cloned().filter(|_| !n.is_empty())
}

/// What the kept voices are at the moment, in a number (0: none): a node that may use one is run again when they change.
pub fn stamp(dirs: &ModelDirs) -> u64 {
    let mut all = String::new();
    for k in kept(dirs) {
        for e in SOUNDS.iter().chain(&["json", "txt", "reference.txt"]) {
            if let Ok(m) = std::fs::metadata(k.file(e)) {
                all += &format!("{} {e} {} {:?}\n", k.name, m.len(), m.modified().ok());
            }
        }
    }
    if all.is_empty() { 0 } else { crate::graph::hash(all.as_bytes()) }
}

/// A name that is one file's, on every system.
fn name_of(s: &str) -> Result<String> {
    let n = s.trim();
    if n.is_empty() || n.len() > 100 || n.starts_with('.') || n.ends_with('.') || n.chars().any(|c| c.is_control() || "/\\:*?\"<>|+()".contains(c)) {
        bail!("{s:?} is no name for a voice: letters, digits, blanks, - and _");
    }
    Ok(n.to_owned())
}

/// Keeps a voice (over one of the same name).
pub fn keep(dirs: &ModelDirs, name: &str, sound: Option<Recorded>, words: &str, voice: &str, how: &str, language: &str) -> Result<Kept> {
    let name = name_of(name)?;
    let dir = folders(dirs).into_iter().next().ok_or_else(|| anyhow!("there is no {KIND} folder"))?;
    if sound.is_none() && voice.trim().is_empty() {
        bail!("a voice is a recording, or words that describe it");
    }
    std::fs::create_dir_all(&dir).with_context(|| dir.display().to_string())?;
    forget(dirs, &name)?;
    let k = Kept { name, dir, sound: None };
    let put = |p: PathBuf, b: &[u8]| -> Result<PathBuf> {
        let tmp = p.with_extension("part");
        std::fs::write(&tmp, b).and_then(|_| std::fs::rename(&tmp, &p)).with_context(|| p.display().to_string())?;
        Ok(p)
    };
    let facts: serde_json::Map<String, Value> = [("voice", voice), ("instructions", how), ("language", language)].into_iter().filter(|f| !f.1.trim().is_empty()).map(|(k, v)| (k.to_owned(), json!(v.trim()))).collect();
    if !facts.is_empty() {
        put(k.file("json"), Value::Object(facts).to_string().as_bytes())?;
    }
    if !words.trim().is_empty() {
        put(k.file("txt"), words.trim().as_bytes())?;
    }
    let sound = match sound {
        Some(Recorded::Samples(x, rate)) => Some(put(k.file("wav"), &pcm::wav(&x, rate))?),
        Some(Recorded::Saved(b)) => Some(put(k.file("pt"), &b)?),
        None => None,
    };
    Ok(Kept { sound, ..k })
}

/// Takes a voice out of the folder: whether there was one.
pub fn forget(dirs: &ModelDirs, name: &str) -> Result<bool> {
    let Some(k) = kept(dirs).into_iter().find(|k| k.name == name.trim()) else { return Ok(false) };
    for e in SOUNDS.iter().chain(&["json", "txt", "reference.txt"]) {
        let p = k.file(e);
        if p.is_file() {
            std::fs::remove_file(&p).with_context(|| p.display().to_string())?;
        }
    }
    Ok(true)
}

/// ZipEnhancer (engine/src/models/zipenhancer.h), role "denoiser".
pub const DENOISER: &str = "zipenhancer";
/// What it reads and gives, and how loud VoxCPM's package makes what comes out (LUFS).
const CLEAN_RATE: u32 = 16_000;
const CLEAN_LOUD: f64 = -20.0;

/// A recording without its noise.
async fn without_noise(ctx: &Ctx<'_>, x: Vec<f32>, rate: u32) -> Result<Vec<f32>> {
    let dirs = ctx.app.inst().dirs();
    let (from, to) = (ctx.file("noisy.f32"), ctx.file("clean.f32"));
    let file = from.clone();
    let model = tokio::task::spawn_blocking(move || -> Result<PathBuf> {
        let m = dirs.first(KIND, |p| crate::models::classify(p).family == DENOISER);
        let m = m.ok_or_else(|| anyhow!("the noise remover is not there: ZipEnhancer's pytorch_model.bin (GET /v1/audio/models names its page) belongs into the {KIND} folder"))?;
        std::fs::write(&file, pcm::resample(&x, rate, CLEAN_RATE).iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        Ok(m.1)
    })
    .await??;
    let done = ctx.engine(json!({"cmd": "denoise", "model": model, "input": from, "output": to})).await?;
    let n = done["samples"].as_u64().unwrap_or(0) as usize;
    tokio::task::spawn_blocking(move || -> Result<Vec<f32>> {
        let _ = std::fs::remove_file(&from);
        let mut x = crate::speech::samples_in(&to, &[n])?.swap_remove(0);
        if let Some(l) = pcm::loudness(&x, CLEAN_RATE) {
            let k = 10f64.powf((CLEAN_LOUD - l) / 20.0) as f32;
            x.iter_mut().for_each(|v| *v *= k);
        }
        Ok(x)
    })
    .await?
}

/// A voice's recordings as one sound at `rate`, a fifth of a second between them, and all their words. A single one as it is. `clean`: without their noise.
pub async fn one(ctx: &Ctx<'_>, takes: &[Take], rate: u32, clean: bool) -> Result<(Vec<f32>, u32, String)> {
    let mut all = Vec::new();
    let mut own = rate;
    for t in takes {
        if saved(&t.sound).is_some() {
            bail!("this voice was saved by OmniVoice: codes of its codec, for OmniVoice alone. Other models need the recording");
        }
        let (mut x, mut r) = crate::speech::heard(ctx, &t.sound, "the reference sound", MAX_REFERENCE).await?;
        if clean {
            (x, r) = (without_noise(ctx, x, r).await?, CLEAN_RATE);
        }
        if takes.len() == 1 {
            (all, own) = (x, r);
            continue;
        }
        if !all.is_empty() {
            all.resize(all.len() + rate as usize / 5, 0.0);
        }
        all.extend(tokio::task::spawn_blocking(move || pcm::resample(&x, r, rate)).await?);
        if all.len() > MAX_REFERENCE * rate as usize {
            bail!("the recordings of one voice are longer than {MAX_REFERENCE} seconds together: 3 to 10 are best");
        }
    }
    // (words of all of them, or of none: what is said and not told would be heard as something else)
    let words: Vec<&str> = takes.iter().map(|t| t.words.trim()).collect();
    if words.iter().any(|w| w.is_empty()) && words.iter().any(|w| !w.is_empty()) {
        bail!("the words of some recordings of a voice are missing: give those of all, or of none");
    }
    Ok((all, own, if takes.len() == 1 { takes[0].words.clone() } else { words.join(" ") }))
}

// ------------------------------------------------------------------ the nodes

pub fn title(ty: &str) -> Option<&'static str> {
    Some(match ty {
        "voice" => "Voice",
        "keep-voice" => "Save Voice",
        _ => return None,
    })
}

pub async fn run_node(ctx: &Ctx<'_>, ty: &str, ins: &Inputs<'_>) -> Result<Option<Vec<Vec<Item>>>> {
    let dirs = ctx.app.inst().dirs();
    Ok(Some(match ty {
        "voice" => {
            let kept = ins.str_("kept");
            let mut v = if kept.trim().is_empty() {
                Voice::default()
            } else {
                find(&dirs, &kept).ok_or_else(|| anyhow!("there is no voice kept as {kept:?}"))?.voice()?
            };
            let words = ins.texts("ref_text");
            let own: Vec<Take> = ins.list("audio").into_iter().enumerate().map(|(k, sound)| Take { sound, words: at(&words, k).filter(|_| k < words.len()).unwrap_or_default() }).collect();
            if !own.is_empty() {
                v.takes = own;
            }
            // (a recording as the codes a model makes of it: Drama 3 hears them in its place)
            if let Some(c) = ins.lit("codes").and_then(Value::as_str) {
                let sound = Item::File(Arc::new(Output { bytes: Vec::new(), mime: "audio/wav", width: 0, height: 0, seed: 0, params: json!({"audio": true, "codes": c}), timings: json!({}) }));
                v.takes = vec![Take { sound, words: words.into_iter().next().unwrap_or_default() }];
            }
            if let Some(sound) = ins.list("prompt_audio").into_iter().next() {
                let words = ins.texts("prompt_text").into_iter().next().unwrap_or_default();
                if words.trim().is_empty() {
                    bail!("the words said in the recording to go on from are missing");
                }
                v.ahead = Some(Take { sound, words });
            }
            for key in ["voice", "instructions", "language", "name"] {
                let s = ins.texts(key).into_iter().next().unwrap_or_default();
                if s.trim().is_empty() {
                    continue;
                }
                v.kept &= matches!(key, "language" | "name");
                *match key {
                    "voice" => &mut v.voice,
                    "instructions" => &mut v.how,
                    "language" => &mut v.language,
                    _ => &mut v.name,
                } = s;
            }
            vec![vec![Item::Voice(Arc::new(v))]]
        }
        "keep-voice" => {
            let v = ins.one("voice", "a voice", |i| if let Item::Voice(v) = i { Some(v.clone()) } else { None })?;
            let name = [ins.str_("name"), v.name.clone()].into_iter().find(|n| !n.trim().is_empty()).ok_or_else(|| anyhow!("a voice needs a name to be kept under"))?;
            if !v.mix.is_empty() || v.ahead.is_some() {
                bail!("a mixed voice, or one that goes on from another recording, cannot be kept: keep what it is made of");
            }
            let (sound, words) = if v.takes.is_empty() {
                (None, String::new())
            } else if let [Take { sound, words }] = &v.takes[..] {
                match saved(sound) {
                    Some(b) => (Some(Recorded::Saved(b)), words.clone()),
                    None => {
                        let (x, rate, words) = one(ctx, &v.takes, 48_000, false).await?;
                        (Some(Recorded::Samples(x, rate)), words)
                    }
                }
            } else {
                let (x, rate, words) = one(ctx, &v.takes, 48_000, false).await?;
                (Some(Recorded::Samples(x, rate)), words)
            };
            let k = tokio::task::spawn_blocking(move || keep(&dirs, &name, sound, &words, &v.voice, &v.how, &v.language)).await??;
            vec![vec![Item::Text(k.name.into())]]
        }
        _ => return Ok(None),
    }))
}

// ------------------------------------------------------------------ the inference API

pub fn routes() -> Router<Arc<App>> {
    Router::new().route("/v1/audio/voices", get(list).post(create)).route("/v1/audio/voices/{name}", get(sound).delete(remove))
}

async fn list(State(app): State<Arc<App>>) -> Json<Value> {
    let dirs = app.inst().dirs();
    Json(
        tokio::task::spawn_blocking(move || {
            // the names the models have, and those kept
            let mut names: Vec<String> = Vec::new();
            for m in dirs.entries(KIND).into_iter().map(|(_, d, n)| d.join(n)) {
                let i = crate::models::classify(&m);
                if i.role == "speech" {
                    names.extend(crate::speech::can(&m, &i)["voices"].as_array().into_iter().flatten().filter_map(|v| v.as_str().map(str::to_owned)));
                }
            }
            let own = kept(&dirs);
            names.extend(own.iter().map(|k| k.name.clone()));
            let mut seen = std::collections::HashSet::new();
            names.retain(|n| seen.insert(n.clone()));
            json!({"object": "list", "voices": names, "uploaded_voices": own.iter().map(Kept::listed).collect::<Vec<_>>()})
        })
        .await
        .unwrap_or_else(|_| json!({"object": "list", "voices": [], "uploaded_voices": []})),
    )
}

async fn create(State(app): State<Arc<App>>, mut m: Multipart) -> ApiResult<Json<Value>> {
    let bad = |e: anyhow::Error| err(StatusCode::BAD_REQUEST, format!("{e:#}"));
    let mut f = std::collections::HashMap::<String, String>::new();
    let mut bytes = Vec::new();
    while let Some(p) = m.next_field().await.map_err(|e| bad(e.into()))? {
        let name = p.name().unwrap_or_default().to_owned();
        match name.as_str() {
            "audio_sample" | "file" => bytes = p.bytes().await.map_err(|e| bad(e.into()))?.to_vec(),
            // (whose voice it is, and that they agree: the caller's to know. It is not kept)
            "consent" => drop(p.bytes().await),
            "name" | "ref_text" | "speaker_description" | "voice" | "instructions" | "language" => {
                f.insert(name, p.text().await.map_err(|e| bad(e.into()))?);
            }
            n => return Err(bad(anyhow!("unknown field {n:?}: name, audio_sample, ref_text, speaker_description, instructions, language"))),
        }
    }
    let mut said = |k: &str| f.remove(k).unwrap_or_default();
    let (name, words, voice, how, language) = (said("name"), said("ref_text"), [said("voice"), said("speaker_description")].into_iter().find(|s| !s.is_empty()).unwrap_or_default(), said("instructions"), said("language"));
    name_of(&name).map_err(bad)?;
    let sound = if bytes.is_empty() {
        None
    } else if crate::saved_voice::is(&bytes) {
        crate::saved_voice::read(&bytes).map_err(bad)?;
        Some(Recorded::Saved(bytes))
    } else {
        let p = std::env::temp_dir().join(format!("korat-voice-{}.in", uuid::Uuid::new_v4().simple()));
        tokio::fs::write(&p, &bytes).await.map_err(|e| bad(e.into()))?;
        let _gone = crate::speech::Given(p.clone());
        let (x, rate) = crate::media::mono(&p, "the recording", MAX_REFERENCE, None).await.map_err(bad)?;
        if x.iter().all(|v| v.abs() < 1e-4) {
            return Err(bad(anyhow!("nothing is to be heard in the recording")));
        }
        Some(Recorded::Samples(x, rate))
    };
    let dirs = app.inst().dirs();
    let k = tokio::task::spawn_blocking(move || keep(&dirs, &name, sound, &words, &voice, &how, &language)).await.map_err(|e| bad(e.into()))?.map_err(bad)?;
    Ok(Json(json!({"success": true, "voice": k.listed()})))
}

async fn sound(State(app): State<Arc<App>>, axum::extract::Path(name): axum::extract::Path<String>) -> ApiResult<Response> {
    let none = || err(StatusCode::NOT_FOUND, format!("there is no voice kept as {name:?}"));
    let k = find(&app.inst().dirs(), &name).ok_or_else(none)?;
    let p = k.sound.ok_or_else(|| err(StatusCode::NOT_FOUND, "this voice is a description: it has no recording"))?;
    let bytes = tokio::fs::read(&p).await.map_err(|_| none())?;
    let mime = match p.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase().as_str() {
        "mp3" => "audio/mpeg",
        "flac" => "audio/flac",
        "ogg" | "opus" => "audio/ogg",
        "m4a" | "aac" => "audio/mp4",
        "webm" => "audio/webm",
        "pt" => "application/octet-stream",
        _ => "audio/wav",
    };
    Ok(([(header::CONTENT_TYPE, mime)], bytes).into_response())
}

async fn remove(State(app): State<Arc<App>>, axum::extract::Path(name): axum::extract::Path<String>) -> ApiResult<Json<Value>> {
    let dirs = app.inst().dirs();
    let there = find(&dirs, &name).map(|k| k.name);
    match there {
        Some(n) if forget(&dirs, &n).map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}")))? => Ok(Json(json!({"success": true, "message": format!("Voice '{n}' deleted")}))),
        _ => Err(err(StatusCode::NOT_FOUND, format!("there is no voice kept as {name:?}"))),
    }
}

/// A voice by what a request calls it: one kept under that name, several put together. None: neither, the model has to know it (or it describes one).
pub fn called(dirs: &ModelDirs, name: &str) -> Result<Option<Voice>> {
    if let Some(k) = find(dirs, name) {
        return k.voice().map(Some);
    }
    let Some(m) = crate::script::mix(name) else { return Ok(None) };
    let found: Vec<Option<Kept>> = m.iter().map(|(n, _)| find(dirs, n)).collect();
    if found.iter().all(Option::is_none) {
        return Ok(None);
    }
    let mut v = Voice { name: name.to_owned(), ..Voice::default() };
    for ((n, share), k) in m.iter().zip(found) {
        v.mix.push((Arc::new(k.ok_or_else(|| anyhow!("there is no voice kept as {n:?}"))?.voice()?), *share));
    }
    Ok(Some(v))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn home(n: &str) -> (PathBuf, ModelDirs) {
        let d = std::env::temp_dir().join(format!("korat-voices-{n}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let m = ModelDirs::under(&d);
        (d, m)
    }

    #[test]
    fn voices_are_kept_and_found() {
        let (d, dirs) = home("kept");
        assert!(kept(&dirs).is_empty() && find(&dirs, "").is_none());
        let tone: Vec<f32> = (0..24_000).map(|i| (i as f32 * 0.05).sin() * 0.5).collect();
        keep(&dirs, " Alice ", Some(Recorded::Samples(tone.clone(), 24_000)), "Hello there. ", "", "softly", "en").unwrap();
        keep(&dirs, "Old Man", None, "", "male, elderly", "", "").unwrap();
        let names = |d: &ModelDirs| kept(d).into_iter().map(|k| k.name).collect::<Vec<_>>();
        assert_eq!(names(&dirs), ["Alice", "Old Man"]);
        let a = find(&dirs, "alice").unwrap().voice().unwrap();
        assert_eq!((a.name.as_str(), a.how.as_str(), a.language.as_str(), a.takes.len(), a.takes[0].words.as_str()), ("Alice", "softly", "en", 1, "Hello there."));
        let Item::File(o) = &a.takes[0].sound else { panic!() };
        assert_eq!(o.bytes, pcm::wav(&tone, 24_000));
        let m = find(&dirs, "Old Man").unwrap();
        assert!(m.sound.is_none() && m.voice().unwrap().voice == "male, elderly");
        // one of OmniVoice's own: as it is, and for it alone
        let pt = crate::saved_voice::tests::file(1, &vec![5; 80], 8, "Hello.", 0.05);
        keep(&dirs, "Saved", Some(Recorded::Saved(pt.clone())), "", "", "", "").unwrap();
        let v = find(&dirs, "Saved").unwrap().voice().unwrap();
        assert_eq!((saved(&v.takes[0].sound), v.takes[0].words.as_str()), (Some(pt), "Hello."));
        assert_eq!(listed(&dirs)[2]["saved_by"], "omnivoice");
        assert!(saved(&a.takes[0].sound).is_none() && forget(&dirs, "Saved").unwrap() && find(&dirs, "Saved").is_none());
        // over an old one: nothing of it stays
        keep(&dirs, "Alice", None, "", "a robot", "", "").unwrap();
        let a = find(&dirs, "Alice").unwrap();
        assert!(a.sound.is_none() && a.words().is_empty() && a.voice().unwrap().how.is_empty());
        assert!(forget(&dirs, "Alice").unwrap() && !forget(&dirs, "Alice").unwrap());
        assert_eq!(names(&dirs), ["Old Man"]);
        // files of other programs
        let v = d.join("models/speech_models/voices");
        std::fs::write(v.join("Clint.mp3"), b"x").unwrap();
        std::fs::write(v.join("Clint.reference.txt"), "Go ahead.").unwrap();
        std::fs::write(v.join("notes.md"), "x").unwrap();
        assert_eq!(names(&dirs), ["Clint", "Old Man"]);
        assert_eq!(find(&dirs, "Clint").unwrap().words(), "Go ahead.");
        for bad in ["", "../x", "a/b", ".x", "a+b", "x(1)", "a:b"] {
            assert!(keep(&dirs, bad, None, "", "y", "", "").is_err(), "{bad}");
        }
        assert!(keep(&dirs, "nobody", None, "words", " ", "", "").unwrap_err().to_string().contains("a recording, or words"));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_name_may_be_several_voices() {
        let (d, dirs) = home("mix");
        keep(&dirs, "Ann", None, "", "x", "", "").unwrap();
        keep(&dirs, "Ben", None, "", "y", "", "").unwrap();
        assert_eq!(called(&dirs, "ann").unwrap().unwrap().voice, "x");
        let m = called(&dirs, "Ann(3)+Ben(1)").unwrap().unwrap();
        assert_eq!(m.mix.iter().map(|(v, k)| (v.name.as_str(), *k)).collect::<Vec<_>>(), [("Ann", 0.75), ("Ben", 0.25)]);
        assert!(called(&dirs, "vivian(2)+serena(1)").unwrap().is_none() && called(&dirs, "a young woman").unwrap().is_none());
        assert!(called(&dirs, "Ann+Zoe").err().unwrap().to_string().contains("Zoe"));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_path_is_no_voice() {
        let (d, dirs) = home("path");
        std::fs::create_dir_all(d.join("models/speech_models/voices")).unwrap();
        std::fs::write(d.join("models/speech_models/x.wav"), b"x").unwrap();
        assert!(find(&dirs, "../x").is_none());
        let _ = std::fs::remove_dir_all(&d);
    }
}
