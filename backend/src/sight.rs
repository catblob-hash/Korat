//! Pictures and videos in a conversation with a language model folder's model: which it takes, what its official processor
//! writes into the prompt for each, how many tokens they come to, and the files korat-llm reads them from
//! (engine/src/llm/media.h, whose sizes these are: it scales the pixels, this side decodes, turns and picks frames).
//!
//! The makers' code this follows: transformers' processors of Qwen3-VL (Qwen3.5's too), mistral-common for NemoChonk's pictures, transformers' of Muse Glimmer with what 1.5's makers changed
//! for vLLM and SGLang (blocks of 56 pixels in a video).

use crate::jobs::media_tool;
#[cfg(test)]
use crate::llm_config::{Config, CHONK, MUSE};
use anyhow::{anyhow, bail, Result};
use image::RgbaImage;
use serde_json::{json, Value};
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokenizers::Tokenizer;

/// A piece of a message, in the order it was given.
#[derive(Clone)]
pub enum Bit {
    Text(String),
    Picture(Arc<RgbaImage>),
    Video(Film),
}

/// A video as a request brings it.
#[derive(Clone)]
pub enum Film {
    /// any file ffmpeg reads
    File(Arc<Vec<u8>>),
    /// frames, and how many of them a second has: all of them are shown
    Frames(Vec<Arc<RgbaImage>>, f64),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum What {
    Picture,
    Video,
}

impl Bit {
    pub fn what(&self) -> Option<What> {
        match self {
            Bit::Text(_) => None,
            Bit::Picture(_) => Some(What::Picture),
            Bit::Video(_) => Some(What::Video),
        }
    }
}

/// What a request may ask of the processor (vLLM's `mm_processor_kwargs`); None: as the model's makers have it.
#[derive(Clone, Default, Debug, PartialEq)]
pub struct Wish {
    /// pixels
    pub min_pixels: Option<u64>,
    pub max_pixels: Option<u64>,
    /// frames a second
    pub fps: Option<f64>,
    /// frames in all, at most
    pub frames: Option<u32>,
    /// tokens of a picture, of a video's step, at most (Muse Glimmer's names for `max_pixels`)
    pub tokens: Option<u32>,
    pub step_tokens: Option<u32>,
}

impl Wish {
    pub fn read(v: &Value) -> Result<Self> {
        let mut w = Wish::default();
        for (k, v) in v.as_object().into_iter().flatten().filter(|(_, v)| !v.is_null()) {
            let bad = || anyhow!("mm_processor_kwargs.{k}: {v} is not a value it takes");
            let n = |lo: u64, hi: u64| v.as_u64().filter(|x| (lo..=hi).contains(x)).ok_or_else(bad);
            match k.as_str() {
                "min_pixels" => w.min_pixels = Some(n(1, 1 << 40)?),
                "max_pixels" => w.max_pixels = Some(n(1024, 1 << 40)?),
                "size" => {
                    let of = |e: &str| v[e].as_u64().filter(|x| *x > 0);
                    (w.min_pixels, w.max_pixels) = (of("shortest_edge").or(w.min_pixels), of("longest_edge").or(w.max_pixels));
                }
                "fps" => w.fps = Some(v.as_f64().filter(|f| *f > 0.0 && *f <= 1000.0).ok_or_else(bad)?),
                "num_frames" | "max_frames" | "max_num_frames" => w.frames = Some(n(1, 4096)? as u32),
                "max_image_tokens" => w.tokens = Some(n(1, 1 << 20)? as u32),
                "max_video_frame_tokens" => w.step_tokens = Some(n(1, 1 << 20)? as u32),
                _ => bail!("mm_processor_kwargs.{k} is not known (min_pixels, max_pixels, max_image_tokens, max_video_frame_tokens, fps, num_frames)"),
            }
        }
        Ok(w)
    }
}

/// What a folder's model takes besides text.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Takes {
    /// pictures
    pub sees: bool,
    /// ... and videos
    pub films: bool,
    /// its pictures go through an encoder of their own, whose precision can be chosen (`--vision`)
    pub tower: bool,
}

impl Takes {
    /// Why it does not take one of these.
    pub fn check(&self, w: What) -> Result<()> {
        match w {
            What::Picture if !self.sees => bail!("this model does not take pictures"),
            What::Video if !self.films => bail!("this model does not take videos"),
            _ => Ok(()),
        }
    }

    /// As /studio/models and /v1/models list them, besides text.
    pub fn names(&self) -> Vec<&'static str> {
        let mut v = Vec::new();
        v.extend(self.sees.then_some("image"));
        v.extend(self.films.then_some("video"));
        v
    }
}

/// A GGUF language model of Qwen's, or a Muse Glimmer, with the encoder of its pictures beside it (llama.cpp's `mmproj-*.gguf`): that file.
#[cfg(test)]
pub fn mmproj(model: &Path) -> Option<PathBuf> {
    let f = crate::gguf_lm::file(model)?;
    let g = crate::models::gguf(&f)?;
    match g.str("general.architecture") {
        "qwen35" | "qwen35moe" | "qwen4exp" | "qwen3vl" => crate::models::mmproj_for(&f),
        // (which of the two it is of is said there, gguf_lm.rs `config_of`)
        "muse-glimmer" => crate::models::mmproj_for(&f).filter(|_| Config::read(&f).is_some_and(|c| c.top()["vision_config"].is_object())),
        _ => None,
    }
}

/// By the folder's configuration and the names in its files (a folder may have the language model alone).
#[cfg(test)]
pub fn takes(dir: &Path) -> Takes {
    if mmproj(dir).is_some() {
        return Takes { sees: true, films: true, tower: true };
    }
    let look = || -> Option<Takes> {
        let c = Config::read(dir)?;
        let vision = &c.top()["vision_config"];
        if c.model_type() == CHONK && vision.is_object() {
            // (a GGUF file: by what lies beside it, gguf_lm.rs `config_of`)
            let sees = crate::packed::is_file(dir) || crate::llm_config::names(dir)?.iter().any(|n| n.ends_with("patch_conv.weight"));
            return Some(Takes { sees, films: false, tower: sees });
        }
        if c.model_type() == MUSE {
            let sees = vision.is_object() && crate::llm_config::names(dir)?.iter().any(|n| n.ends_with("vision_tower.patch_embedder.patch_embedding.weight"));
            return Some(Takes { sees, films: sees, tower: sees });
        }
        let of = vision["model_type"].as_str().or(vision.is_object().then(|| c.model_type()))?;
        if !c.top()["text_config"].is_object() || !(of.starts_with("qwen3_vl") || of.starts_with("qwen3_5") || of.starts_with("qwen4")) {
            return None;
        }
        let names = crate::llm_config::names(dir)?;
        let sees = ["", "model."].iter().any(|p| names.contains(&format!("{p}visual.patch_embed.proj.weight")));
        Some(Takes { sees, films: sees, tower: sees })
    };
    look().unwrap_or_default()
}

/// The numbers of the model's processor (its files beside the weights; what they do not say as its class has it).
#[derive(Clone, Debug)]
struct Rules {
    patch: i64,
    merge: i64,
    /// pixels of a picture, of a whole video
    pixels: (i64, i64),
    /// no side longer than this, whole blocks upwards, a token behind each line of rows (NemoChonk's)
    longest: Option<i64>,
    film_pixels: (i64, i64),
    fps: f64,
    frames: (u64, u64),
    /// whole blocks in the shape nearest to the picture's (Muse Glimmer's)
    cells: Option<Cells>,
}

/// Muse Glimmer's bounds: the tokens of a picture, of two frames of a video; so many blocks a side of a frame become one token.
#[derive(Clone, Copy, Debug)]
struct Cells {
    picture: i64,
    step: i64,
    pool: i64,
}

/// A model that takes pictures and videos: how they stand in its prompts.
pub struct Sight {
    pub takes: Takes,
    rules: Rules,
    /// what its chat template writes for a picture, a video, and what stands around each
    image: String,
    video: String,
    around: (String, String),
    /// ... around a video, and between its steps, where a time stands without brackets (Muse Glimmer's)
    film: Option<[String; 3]>,
}

/// One of a conversation's pictures or videos, ready for korat-llm.
#[derive(Clone, Debug)]
pub struct Laid {
    what: Option<What>,
    /// its entry of the request's "media"
    pub entry: Value,
    /// the tokens it comes to, and how many of them stand in the prompt as it is sent
    rows: usize,
    sent: usize,
    /// a video's: when each of its steps is, in seconds
    times: Vec<f64>,
}

#[cfg(test)]
fn file(p: PathBuf) -> Value {
    std::fs::read(p).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok()).filter(Value::is_object).unwrap_or(Value::Null)
}

/// What a model takes, by the numbers of its encoder as a plugin has them (docs/plugins.md, "Language models"): looked through here, so that nothing below meets one there cannot be.
pub fn takes_of(s: &Value) -> Result<Takes, String> {
    if s.is_null() {
        return Ok(Takes::default());
    }
    let whole = |v: &Value, k: &str, lo: i64, hi: i64| v[k].as_i64().filter(|n| (lo..=hi).contains(n)).map(|_| ()).ok_or_else(|| format!("sight.{k}: {}", v[k]));
    let or = |v: &Value, k: &str, lo: i64, hi: i64| if v[k].is_null() { Ok(()) } else { whole(v, k, lo, hi) };
    let form = s["form"].as_str().unwrap_or("");
    if !["qwen", "mistral", "muse"].contains(&form) {
        return Err(format!("sight.form: {}: qwen, mistral or muse", s["form"]));
    }
    whole(s, "patch", 1, 256)?;
    or(s, "merge", 1, 16)?;
    or(s, "pool", 1, 16)?;
    let (p, v) = (&s["pictures"], &s["videos"]);
    for x in [p, v] {
        for (k, hi) in [("least", 1 << 40), ("most", 1 << 40), ("longest", 1 << 20), ("cells", 1 << 20)] {
            or(x, k, 1, hi)?;
        }
    }
    if form == "mistral" && p["longest"].is_null() || form == "muse" && (p["cells"].is_null() || v["cells"].is_null()) {
        return Err("sight.pictures: no size".into());
    }
    if v.is_object() && (v["fps"].as_f64().is_none_or(|f| !(f > 0.0 && f <= 1000.0)) || (0..2).any(|i| v["frames"][i].as_u64().is_none_or(|n| !(1..=1 << 20).contains(&n)))) {
        return Err("sight.videos: fps, frames".into());
    }
    Ok(Takes { sees: true, films: v.is_object(), tower: true })
}

impl Sight {
    /// By those numbers (None: its model takes text alone).
    pub fn said(s: &Value, tok: &Tokenizer) -> Option<Self> {
        let takes = takes_of(s).ok().filter(|t| t.sees)?;
        let (p, v) = (&s["pictures"], &s["videos"]);
        let int = |j: &Value, k: &str, or: i64| j[k].as_i64().unwrap_or(or);
        // (the text of the number, else the text)
        let token = |k: &str| {
            let t = &s["tokens"][k];
            t["id"].as_u64().and_then(|i| tok.id_to_token(i as u32)).unwrap_or_else(|| t["name"].as_str().unwrap_or("").to_owned())
        };
        let form = s["form"].as_str().unwrap_or("");
        let film = s["film"].as_array().filter(|l| form == "muse" && l.len() == 3).map(|l| [0, 1, 2].map(|i| l[i].as_str().unwrap_or("").to_owned()));
        let rules = Rules {
            patch: int(s, "patch", 16),
            merge: int(s, "merge", 2),
            pixels: (int(p, "least", 65536), int(p, "most", 16777216)),
            longest: (form == "mistral").then(|| int(p, "longest", 1540)),
            film_pixels: (int(v, "least", 4096), int(v, "most", 25165824)),
            fps: v["fps"].as_f64().unwrap_or(2.0),
            frames: (v["frames"][0].as_u64().unwrap_or(4), v["frames"][1].as_u64().unwrap_or(768)),
            cells: (form == "muse").then(|| Cells { picture: int(p, "cells", 4096), step: int(v, "cells", 256), pool: int(s, "pool", 1) }),
        };
        let around = if form == "mistral" { Default::default() } else { (token("open"), token("close")) };
        // (an empty text would be found everywhere)
        let named = |k: &str| Some(token(k)).filter(|t| !t.is_empty());
        Some(Self { takes, rules, image: named("image")?, video: named("video").unwrap_or_else(|| "<|video_pad|>".into()), around, film })
    }

    /// What its template writes for a picture or a video.
    pub fn mark(&self, w: What) -> String {
        format!("{}{}{}", self.around.0, if w == What::Video { &self.video } else { &self.image }, self.around.1)
    }

    /// A rendered conversation as korat-llm wants it: around each picture and video what the official processor
    /// writes there, one token where it repeats one. `marks`: byte offsets, moved along (one inside or in front of
    /// what is written anew is where that starts).
    pub fn write(&self, text: &str, marks: &[usize], media: &[Laid]) -> Result<(String, Vec<usize>)> {
        let all = [(self.image.as_str(), What::Picture), (self.video.as_str(), What::Video)];
        let mut places: Vec<(usize, usize, What)> = Vec::new();
        for (t, w) in all {
            places.extend(text.match_indices(t).map(|(i, _)| (i, i + t.len(), w)));
        }
        places.sort_unstable_by_key(|p| p.0);
        if places.len() != media.len() || places.iter().zip(media).any(|(p, m)| Some(p.2) != m.what) {
            if places.len() > media.len() {
                bail!("a message's text has {}, which stands for a picture or a video in this model's prompts: leave it out", all.iter().map(|a| a.0).collect::<Vec<_>>().join(" or "));
            }
            bail!("the model's chat template takes no pictures or videos where some of these are (in a system message or in the model's own turns)");
        }
        let (mut out, mut from) = (String::with_capacity(text.len() + 64 * media.len()), 0);
        let mut moved: Vec<Option<usize>> = vec![None; marks.len()];
        for ((a, b, w), m) in places.into_iter().zip(media) {
            let (mut a, mut b) = (a, b);
            if w == What::Video && text[..a].ends_with(&self.around.0) && text[b..].starts_with(&self.around.1) {
                // (the template's pair around the whole video goes: every step has its own)
                (a, b) = (a - self.around.0.len(), b + self.around.1.len());
            }
            let kept = &text[from..a];
            for (i, k) in marks.iter().enumerate() {
                if *k >= from && *k < a {
                    moved[i] = Some(out.len() + k - from);
                } else if *k >= a && *k < b {
                    moved[i] = Some(out.len() + kept.len());
                }
            }
            out += kept;
            let (open, close) = (&self.around.0, &self.around.1);
            match w {
                // (its template writes the token alone)
                What::Picture if self.film.is_some() => out += &self.mark(w),
                What::Picture => out += &self.image,
                What::Video if self.film.is_some() => {
                    let [first, between, last] = self.film.as_ref().unwrap();
                    out += first;
                    out += &m.times.iter().map(|t| format!("Time: {t:.1}s{}", self.video)).collect::<Vec<_>>().join(between);
                    out += last;
                }
                What::Video => m.times.iter().for_each(|t| out += &format!("<{t:.1} seconds>{open}{}{close}", self.video)),
            }
            from = b;
        }
        for (i, k) in marks.iter().enumerate().filter(|(_, k)| **k >= from) {
            moved[i] = Some(out.len() + k - from);
        }
        out += &text[from..];
        Ok((out, moved.into_iter().flatten().collect()))
    }

    // -------------------------------------------------------------- sizes

    /// The rows a picture (`frames` None) or a video of `frames` frames gives.
    fn rows(&self, w: u32, h: u32, frames: Option<u64>, wish: &Wish) -> Result<usize> {
        let r = &self.rules;
        let film = frames.is_some();
        let side = r.patch * r.merge;
        let steps = frames.map_or(1, |n| (n as i64 + 1) / 2);
        if let Some((side, most)) = self.most(film, wish) {
            let (a, b) = cells(h as i64, w as i64, side, most)?;
            return Ok((steps * a * b) as usize);
        }
        if let Some(most) = r.longest {
            let k = (h as f64 / most as f64).max(w as f64 / most as f64);
            // (mistral-common rounds the shrunk side to the nearest, halves to even)
            let of = |v: u32| ((if k > 1.0 { (v as f64 / k).round_ties_even() as i64 } else { v as i64 }).max(1) - 1) / side + 1;
            return Ok((of(h) * of(w) + of(h)) as usize);
        }
        let (lo, hi) = if film { r.film_pixels } else { r.pixels };
        let (lo, hi) = (wish.min_pixels.map_or(lo, |p| p as i64), wish.max_pixels.map_or(hi, |p| p as i64));
        let (a, b) = smart(if film { steps * 2 } else { 1 }, h as i64, w as i64, side, lo, hi, film)?;
        Ok((steps * (a / side) * (b / side)) as usize)
    }

    /// Muse Glimmer's blocks: their side in pixels, and how many there may be. (A request can ask for fewer than the model was made for.)
    fn most(&self, film: bool, wish: &Wish) -> Option<(i64, i64)> {
        let c = self.rules.cells?;
        let side = self.rules.patch * self.rules.merge * if film { c.pool } else { 1 };
        let (most, tokens) = if film { (c.step, wish.step_tokens) } else { (c.picture, wish.tokens) };
        let asked = [tokens.map(i64::from), wish.max_pixels.map(|p| p as i64 / (side * side))];
        Some((side, asked.into_iter().flatten().fold(most, i64::min).max(1)))
    }

    /// The frames of a video of `total` frames, `fps` a second, that the official processor looks at.
    fn pick(&self, total: u64, fps: f64, wish: &Wish) -> Vec<u64> {
        let r = &self.rules;
        let want = (total as f64 / fps * wish.fps.unwrap_or(r.fps)) as u64;
        let most = wish.frames.map_or(r.frames.1, u64::from);
        if r.cells.is_some() {
            let want = (total as f64 * wish.fps.unwrap_or(r.fps) / fps) as u64;
            return in_pairs(total, want.min(most).min(total));
        }
        evenly(total, want.max(r.frames.0).min(most).min(total))
    }

    /// When a video's steps are: the mean of each two frames, or (Muse Glimmer) the first of them.
    fn times(&self, frames: &[u64], fps: f64) -> Vec<f64> {
        if self.rules.cells.is_some() {
            return frames.iter().step_by(2).map(|f| *f as f64 / fps).collect();
        }
        let at = |i: usize| frames[i.min(frames.len() - 1)] as f64 / fps;
        (0..frames.len()).step_by(2).map(|i| (at(i) + at(i + 1)) / 2.0).collect()
    }

    // -------------------------------------------------------------- files

    /// Decodes a conversation's pictures and videos into files in `dir`.
    pub async fn lay(&self, dir: &Path, media: Vec<Bit>, wish: &Wish) -> Result<Vec<Laid>> {
        let (mut out, mut room) = (Vec::new(), MOST_BYTES);
        for (k, bit) in media.into_iter().enumerate() {
            let to = dir.join(k.to_string());
            bit.what().map_or(Ok(()), |w| self.takes.check(w))?;
            let m = match bit {
                Bit::Text(_) => continue,
                Bit::Picture(p) => {
                    let (w, h) = p.dimensions();
                    let rows = self.rows(w, h, None, wish)?;
                    let entry = self.entry(wish, false, json!({"image": to, "w": w, "h": h}));
                    spend(&mut room, w as u64 * h as u64 * 3)?;
                    tokio::task::spawn_blocking(move || std::fs::write(to, rgb(&p))).await??;
                    Laid { what: Some(What::Picture), entry, rows, sent: 1, times: Vec::new() }
                }
                Bit::Video(f) => {
                    self.film(&to, f, wish, &mut room).await?
                }
            };
            out.push(m);
        }
        Ok(out)
    }

    fn entry(&self, wish: &Wish, film: bool, mut v: Value) -> Value {
        if let Some((side, most)) = self.most(film, wish) {
            if self.most(film, &Wish::default()) != Some((side, most)) {
                v["max_pixels"] = json!(most * side * side);
            }
            return v;
        }
        for (key, x) in [("min_pixels", wish.min_pixels), ("max_pixels", wish.max_pixels)] {
            if let Some(x) = x {
                v[key] = json!(x);
            }
        }
        v
    }

    async fn film(&self, to: &Path, f: Film, wish: &Wish, room: &mut u64) -> Result<Laid> {
        let (w, h, n, times) = match f {
            Film::Frames(v, fps) => {
                let (w, h) = v.first().ok_or_else(|| anyhow!("a video without frames"))?.dimensions();
                if let Some(p) = v.iter().find(|p| p.dimensions() != (w, h)) {
                    bail!("a video's frames have one size: {w}x{h} and {}x{}", p.width(), p.height());
                }
                spend(room, w as u64 * h as u64 * 3 * v.len() as u64)?;
                let all: Vec<u64> = (0..v.len() as u64).collect();
                let to = to.to_owned();
                tokio::task::spawn_blocking(move || -> Result<()> {
                    use std::io::Write;
                    let mut o = std::fs::File::create(to)?;
                    v.iter().try_for_each(|p| o.write_all(&rgb(p)))?;
                    Ok(())
                })
                .await??;
                (w, h, all.len() as u64, self.times(&all, fps))
            }
            Film::File(bytes) => {
                let src = to.with_extension("in");
                tokio::fs::write(&src, &*bytes).await?;
                drop(bytes);
                let clip = look_at(&src).await?;
                let mut pick = self.pick(clip.frames, clip.fps, wish);
                let (w, h) = small_enough(clip.w, clip.h, pick.len() as u64);
                spend(room, w as u64 * h as u64 * 3 * pick.len() as u64)?;
                let n = frames_of(&src, &clip, &pick, (w, h), to).await?;
                let _ = tokio::fs::remove_file(&src).await;
                // (a file whose last packets give no picture)
                pick.truncate(n);
                (w, h, n as u64, self.times(&pick, clip.fps))
            }
        };
        if n == 1 && self.rules.cells.is_none() {
            bail!("the video has one frame: this model wants two at least (send it as a picture)");
        }
        let rows = self.rows(w, h, Some(n), wish)?;
        Ok(Laid { what: Some(What::Video), entry: self.entry(wish, true, json!({"video": to, "w": w, "h": h, "n": n})), rows, sent: times.len(), times })
    }
}

/// The tokens `media` adds to a prompt beyond those it has as it is sent.
pub fn more(media: &[Laid]) -> usize {
    media.iter().map(|m| m.rows.saturating_sub(m.sent)).sum()
}

/// What a request's raw files may take, and a video of them (its frames are made smaller: a model sees them smaller still).
const MOST_BYTES: u64 = 1 << 30;
const FILM_BYTES: u64 = 512 << 20;

fn spend(room: &mut u64, n: u64) -> Result<()> {
    *room = room.checked_sub(n).ok_or_else(|| anyhow!("the pictures and videos of one request take more than {} MB as pixels", MOST_BYTES >> 20))?;
    Ok(())
}

/// A picture's pixels without their transparency: laid on white, as PIL pastes it (qwen-vl-utils and vLLM do).
fn rgb(p: &RgbaImage) -> Vec<u8> {
    let mut o = Vec::with_capacity(p.width() as usize * p.height() as usize * 3);
    for q in p.pixels() {
        let a = q.0[3] as u32;
        for c in &q.0[..3] {
            o.push(if a == 255 {
                *c
            } else {
                let t = 255 * (255 - a) + *c as u32 * a + 128;
                (((t >> 8) + t) >> 8) as u8
            });
        }
    }
    o
}

struct Clip {
    w: u32,
    h: u32,
    frames: u64,
    fps: f64,
}

fn plain<'a>(args: &[&'a str]) -> Vec<&'a OsStr> {
    ["-v", "error"].iter().chain(&crate::media::OUTSIDE).chain(args).map(|s| OsStr::new(*s)).collect()
}

/// ffmpeg's output; gone with who waits for it (a client that left).
async fn ffmpeg(args: &[&OsStr]) -> Result<Vec<u8>> {
    let out = media_tool("ffmpeg").args(args).kill_on_drop(true).output().await.map_err(|e| anyhow!("ffmpeg: {e}"))?;
    if !out.status.success() {
        bail!("ffmpeg: {}", String::from_utf8_lossy(&out.stderr).trim());
    }
    Ok(out.stdout)
}

fn unread(what: &str, e: &anyhow::Error) -> anyhow::Error {
    anyhow!("the {what} cannot be read: {}", crate::media::first_line(&e.to_string()))
}

async fn look_at(src: &Path) -> Result<Clip> {
    // (the size of its first frame, turned as the file says)
    let mut a = plain(&["-i"]);
    a.push(src.as_os_str());
    a.extend(["-an", "-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "pipe:1"].map(OsStr::new));
    let png = ffmpeg(&a).await.map_err(|e| unread("video", &e))?;
    let first = crate::images::decode(&png).map_err(|_| anyhow!("the video cannot be read: no frame in it"))?;
    let out = media_tool("ffprobe").args(plain(&["-select_streams", "v:0", "-count_packets", "-show_entries", "stream=nb_read_packets,avg_frame_rate,r_frame_rate", "-of", "json"])).arg(src).output().await.map_err(|e| anyhow!("ffprobe: {e}"))?;
    let v: Value = serde_json::from_slice(&out.stdout).unwrap_or(Value::Null);
    let st = &v["streams"][0];
    let rate = |k: &str| {
        let (a, b) = st[k].as_str()?.split_once('/')?;
        let r = a.parse::<f64>().ok()? / b.parse::<f64>().ok()?;
        (r.is_finite() && r > 0.0 && r <= 1000.0).then_some(r)
    };
    let frames = st["nb_read_packets"].as_str().and_then(|n| n.parse().ok()).unwrap_or(1u64).max(1);
    Ok(Clip { w: first.width(), h: first.height(), frames, fps: rate("avg_frame_rate").or(rate("r_frame_rate")).unwrap_or(24.0) })
}

/// The size `n` frames are read at: their own, or what FILM_BYTES holds.
fn small_enough(w: u32, h: u32, n: u64) -> (u32, u32) {
    let all = w as u64 * h as u64 * 3 * n;
    if all <= FILM_BYTES {
        return (w, h);
    }
    let k = (FILM_BYTES as f64 / all as f64).sqrt();
    let even = |v: u32| ((v as f64 * k / 2.0).floor() as u32).max(1) * 2;
    (even(w), even(h))
}

/// Writes the frames `pick` of a video as raw RGB: how many there were.
async fn frames_of(src: &Path, c: &Clip, pick: &[u64], (w, h): (u32, u32), to: &Path) -> Result<usize> {
    // (numbered on, so that no frame is doubled or left out for the rate's sake)
    let mut vf = format!("select={},setpts=N/FRAME_RATE/TB", pick.iter().map(|i| format!("eq(n\\,{i})")).collect::<Vec<_>>().join("+"));
    if (w, h) != (c.w, c.h) {
        vf += &format!(",scale={w}:{h}:flags=area");
    }
    let mut a = plain(&["-i"]);
    a.push(src.as_os_str());
    a.extend(["-an", "-vf", &vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-y"].map(OsStr::new));
    a.push(to.as_os_str());
    ffmpeg(&a).await.map_err(|e| unread("video", &e))?;
    let (len, one) = (tokio::fs::metadata(to).await?.len(), w as u64 * h as u64 * 3);
    if len == 0 || len % one != 0 {
        bail!("the video did not decode to whole frames of {w}x{h}");
    }
    Ok((len / one) as usize)
}

/// The files of a request's pictures: gone with this.
pub struct Files(PathBuf);

impl Files {
    pub fn new(scratch: &Path) -> Result<Self> {
        let d = scratch.join(format!("seen-{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&d)?;
        Ok(Self(d))
    }
    pub fn dir(&self) -> &Path {
        &self.0
    }
}

impl Drop for Files {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

// ------------------------------------------------------------------ the official sizes (engine/src/llm/pictures.cpp has them too)

#[cfg(test)]
impl Rules {
    fn read(dir: &Path, c: &Config) -> Self {
        let own = |n: &str| file(crate::bare_lm::beside(dir, n));
        let all = own("processor_config.json");
        let part = |k: &str, f: &str| if all[k].is_object() { all[k].clone() } else { own(f) };
        let (p, v) = (part("image_processor", "preprocessor_config.json"), part("video_processor", "video_preprocessor_config.json"));
        let vision = &c.top()["vision_config"];
        let int = |j: &Value, k: &str, or: i64| j[k].as_i64().unwrap_or(or);
        let size = |j: &Value, or: (i64, i64)| (int(j, "min_pixels", int(&j["size"], "shortest_edge", or.0)), int(j, "max_pixels", int(&j["size"], "longest_edge", or.1)));
        let cells = (c.model_type() == MUSE).then(|| {
            // (1.5 has its videos in larger blocks, and more of them; its files say so, and a GGUF file's encoder which of the two it is)
            let ratio = int(vision, "video_compression_ratio", int(&v, "video_compression_ratio", 1)).max(1);
            Cells { picture: int(&p, "max_image_tokens", 4096), step: int(&v, "max_video_frame_tokens", if ratio > 1 { 256 } else { 144 }), pool: (ratio as f64).sqrt() as i64 }
        });
        let frames = match cells {
            Some(c) => (2, int(&v, "num_frames", if c.pool > 1 { 600 } else { 96 }).max(1) as u64),
            None => (int(&v, "min_frames", 4).max(1) as u64, int(&v, "max_frames", 768).max(1) as u64),
        };
        Rules {
            patch: int(vision, "patch_size", if cells.is_some() { 14 } else { 16 }),
            merge: 2,
            pixels: size(&p, (65536, 16777216)),
            longest: (c.model_type() == CHONK).then(|| int(vision, "max_image_size", 1540)),
            film_pixels: size(&v, (4096, 25165824)),
            fps: v["fps"].as_f64().unwrap_or(2.0),
            frames,
            cells,
        }
    }
}

/// numpy.linspace(0, of - 1, n) as whole numbers: to the nearest (a half to the even one).
fn evenly(of: u64, n: u64) -> Vec<u64> {
    if n < 2 {
        return vec![0; n as usize];
    }
    let (last, step) = (of - 1, (of - 1) as f64 / (n - 1) as f64);
    (0..n)
        .map(|i| {
            let x = if i == n - 1 { last as f64 } else { i as f64 * step };
            x.round_ties_even() as u64
        })
        .collect()
}

/// torch.linspace(0, of - 1, n).long(), n the whole pairs of `want` frames: cut off, in 32 bits, the second half counted from the end (Muse Glimmer).
fn in_pairs(of: u64, want: u64) -> Vec<u64> {
    let n = (want / 2 * 2).max(2).min(of);
    if n < 2 {
        return vec![0; n as usize];
    }
    let last = (of - 1) as f32;
    let step = last / (n - 1) as f32;
    (0..n).map(|i| if i < n / 2 { (i as f32 * step) as u64 } else { (last - step * (n - 1 - i) as f32) as u64 }.min(of - 1)).collect()
}

/// Muse Glimmer's grid for a picture: at most `most` blocks of `f` pixels, in the shape nearest to its own: (rows, columns).
fn cells(h: i64, w: i64, f: i64, most: i64) -> Result<(i64, i64)> {
    if w < 1 || h < 1 {
        bail!("a picture of {w}x{h}");
    }
    let (mut a, mut b) = (h as f64 / f as f64, w as f64 / f as f64);
    let shape = b / a;
    if a * b > most as f64 {
        a = (most as f64 / shape).sqrt();
        b = a * shape;
    }
    // two may be as near as each other (every square's are): then the first in Python's set of them, which is a table of eight places by the pairs' hashes
    let mut table: [Option<(i64, i64)>; 8] = [None; 8];
    for p in [(a.floor(), b.floor()), (a.floor(), b.ceil()), (a.ceil(), b.floor()), (a.ceil(), b.ceil())].map(|(a, b)| (a as i64, b as i64)) {
        const FIRST: u64 = 2_870_177_450_012_600_261;
        let mut x = [p.0, p.1].iter().fold(FIRST, |x, v| x.wrapping_add((*v as u64).wrapping_mul(14_029_467_366_897_019_727)).rotate_left(31).wrapping_mul(11_400_714_785_074_694_791));
        x = x.wrapping_add(2 ^ (FIRST ^ 3_527_539));
        let mut i = x & 7;
        while table[i as usize].is_some_and(|q| q != p) {
            x >>= 5;
            i = (i * 5 + 1).wrapping_add(x) & 7;
        }
        table[i as usize] = Some(p);
    }
    let off = |p: &(i64, i64)| (p.0 as f64 / p.1 as f64 - h as f64 / w as f64).abs();
    let mut best: Option<(i64, i64)> = None;
    for p in table.into_iter().flatten().filter(|p| p.0 >= 1 && p.1 >= 1 && p.0 * p.1 <= most) {
        if best.is_none_or(|q| off(&p) < off(&q)) {
            best = Some(p);
        }
    }
    let near = |v: f64| (v.round_ties_even() as i64).max(1);
    Ok(best.unwrap_or((near(a), near(b))))
}

/// Multiples of `f` with between `lo` and `hi` pixels over `t` frames.
pub(crate) fn smart(t: i64, mut h: i64, mut w: i64, f: i64, lo: i64, hi: i64, grow: bool) -> Result<(i64, i64)> {
    if grow && (h < f || w < f) {
        let s = (f as f64 / h as f64).max(f as f64 / w as f64);
        (h, w) = ((h as f64 * s) as i64, (w as f64 * s) as i64);
    }
    if h.max(w) as f64 / h.min(w) as f64 > 200.0 {
        bail!("a picture of {w}x{h}: one side is more than 200 times the other");
    }
    let to = |v: i64| (v as f64 / f as f64).round_ties_even() as i64 * f;
    let (a, b) = (to(h), to(w));
    Ok(if t * a * b > hi {
        let k = ((t * h * w) as f64 / hi as f64).sqrt();
        let down = |v: i64| ((v as f64 / k / f as f64).floor() as i64 * f).max(f);
        (down(h), down(w))
    } else if t * a * b < lo {
        let k = (lo as f64 / (t * h * w) as f64).sqrt();
        let up = |v: i64| (v as f64 * k / f as f64).ceil() as i64 * f;
        (up(h), up(w))
    } else {
        (a, b)
    })
}

#[cfg(test)]
pub mod tests;
