//! What is where in a picture or a video, as masks (SAM 3): the objects that phrases name, those that marks point at (points and a box
//! each), or everything like the examples in boxes.

use super::{command, made, write_pictures};
use crate::film::{self, open_video, Film};
use crate::graph::{image_list, Ctx, Inputs, Item};
use crate::images;
use anyhow::{anyhow, bail, Context, Result};
use image::RgbaImage;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

/// Phrases at once (the engine follows the objects of each by itself).
const PHRASES: usize = 8;
/// Objects of a video that get a video each.
const MOST_FILMS: usize = 32;
/// The objects' colours over the picture.
const COLOURS: [[u8; 3]; 10] = [[64, 156, 255], [255, 149, 0], [48, 209, 88], [255, 69, 100], [191, 90, 242], [255, 214, 10], [100, 210, 255], [255, 120, 60], [120, 220, 130], [230, 120, 200]];

/// The phrases of a text: one a line, or with commas between them.
pub fn phrases(s: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for p in s.split(['\n', ',', ';', '，', '；', '、']).map(|p| p.split_whitespace().collect::<Vec<_>>().join(" ")).filter(|p| !p.is_empty()) {
        if !out.contains(&p) {
            out.push(p);
        }
    }
    out
}

/// What was asked for, checked: the phrases, and whether there is a mark that says where an object is.
pub fn check(words: &str, marks: &Value, like: bool) -> Result<Vec<String>> {
    let p = phrases(words);
    if p.len() > PHRASES {
        bail!("{} phrases, {PHRASES} are the most", p.len());
    }
    let none = Vec::new();
    let marks = match marks {
        Value::Null => &none,
        Value::Array(a) => a,
        _ => bail!("marks is a list"),
    };
    let place = |v: &Value| v.as_f64().is_some_and(|v| (0.0..=1.0).contains(&v));
    for m in marks {
        let good = match m.get("box") {
            Some(b) => b.as_array().is_some_and(|b| b.len() == 4 && b.iter().all(place) && b[2].as_f64() > b[0].as_f64() && b[3].as_f64() > b[1].as_f64()),
            None => place(&m["x"]) && place(&m["y"]),
        };
        if !good {
            bail!("a mark is {{\"x\", \"y\"}} or {{\"box\": [x0, y0, x1, y1]}}, places from 0 to 1 of the picture: {m}");
        }
        for (k, least) in [("object", 1), ("frame", 0)] {
            if m.get(k).is_some_and(|v| v.as_u64().is_none_or(|v| v < least)) {
                bail!("a mark's {k} is a whole number from {least} on: {m}");
            }
        }
    }
    let kept = |m: &&Value| m["keep"].as_bool().unwrap_or(true);
    let pointed = marks.iter().filter(kept).any(|m| !like || m.get("box").is_some());
    if like && !marks.iter().any(|m| m.get("box").is_some()) {
        bail!("examples are boxes: there is none");
    }
    if p.is_empty() && !pointed {
        bail!("say what to look for, or mark it on the picture");
    }
    Ok(p)
}

pub async fn run(ctx: &Ctx<'_>, ins: &Inputs<'_>) -> Result<Vec<Vec<Item>>> {
    let (images, videos) = (image_list(ins, "image")?, ins.list("video"));
    if images.is_empty() && videos.is_empty() {
        bail!("connect a picture or a video");
    }
    let (marks, like) = (ins.lit("marks").cloned().unwrap_or(Value::Null), ins.b("like", false));
    let words = check(&ins.str_("words"), &marks, like)?;
    if like && !videos.is_empty() {
        bail!("examples are for pictures: in a video name the objects, or mark each one");
    }
    let mut cmd = command(ctx, ins, if videos.is_empty() { "segment" } else { "segment-video" }).await?;
    // (boxes alone: the word the detector was trained to be asked with then)
    let said: Vec<&str> = if words.is_empty() && like { vec!["visual"] } else { words.iter().map(String::as_str).collect() };
    let mut tokens = Vec::new();
    for w in &said {
        tokens.push(json!({"tokens": crate::clip::tokens(w)?}));
    }
    cmd["words"] = json!(tokens);
    if marks.is_array() {
        cmd["marks"] = marks;
    }
    cmd["like"] = json!(like);
    cmd["score"] = json!(ins.f("score").unwrap_or(0.5).clamp(0.01, 0.99));
    let merge = ins.b("merge", true);
    let mut out = vec![vec![], vec![], vec![], vec![]];
    for part in images.chunks(16) {
        let (inputs, file) = (write_pictures(ctx, part).await?, ctx.file("masks"));
        let mut cmd = cmd.clone();
        cmd["images"] = json!(inputs);
        cmd["output"] = json!(file);
        let done = ctx.engine(cmd).await?;
        for i in &inputs {
            let _ = tokio::fs::remove_file(i["path"].as_str().unwrap_or("")).await;
        }
        let runs = Arc::new(Runs::read(file).await?);
        for (k, im) in part.iter().enumerate() {
            let mine: Vec<Value> = done["masks"].as_array().into_iter().flatten().filter(|m| m["picture"].as_u64() == Some(k as u64)).cloned().collect();
            let objects: Vec<Value> = mine.iter().map(|m| told(m, &words)).collect();
            out[2].push(Item::Text(json!({"width": im.width(), "height": im.height(), "objects": objects}).to_string().into()));
            let (im, runs, uses) = (im.clone(), runs.clone(), (ins.uses(0), ins.uses(3)));
            let (masks, seen) = tokio::task::spawn_blocking(move || picture(&im, &runs, &mine, merge, uses)).await??;
            out[0].extend(masks);
            out[3].extend(seen);
        }
    }
    for it in videos {
        ctx.cancelled()?;
        let c = open_video(ctx, &it).await?;
        let file = ctx.file("masks");
        let mut cmd = cmd.clone();
        cmd["output"] = json!(file);
        let done = film::run(ctx, cmd, &c, None, json!({"width": c.w, "height": c.h})).await?;
        let runs = Runs::read(file).await?;
        let frames = done["timings"]["frames"].as_u64().unwrap_or(c.frames);
        let mut at: BTreeMap<u64, Vec<&Value>> = BTreeMap::new();
        let mut objects: BTreeMap<u64, Value> = BTreeMap::new();
        for m in done["masks"].as_array().into_iter().flatten() {
            let (t, k) = (m["frame"].as_u64().unwrap_or(0), m["object"].as_u64().unwrap_or(0));
            at.entry(t).or_default().push(m);
            let o = objects.entry(k).or_insert_with(|| {
                let mut o = told(m, &words);
                o["first"] = json!(t);
                if let Some(o) = o.as_object_mut() {
                    o.remove("box");
                }
                o
            });
            o["last"] = json!(t.max(o["last"].as_u64().unwrap_or(0)));
            o["first"] = json!(t.min(o["first"].as_u64().unwrap_or(t)));
        }
        let boxes: Vec<Value> = at.iter().flat_map(|(t, l)| l.iter().map(move |m| json!({"frame": t, "object": m["object"], "box": m["box"], "score": m["score"]}))).collect();
        out[2].push(Item::Text(json!({"width": c.w, "height": c.h, "fps": c.fps, "frames": frames, "objects": objects.values().collect::<Vec<_>>(), "boxes": boxes}).to_string().into()));
        let (w, h) = (c.w as usize, c.h as usize);
        if ins.uses(1) {
            // (a video for all of them, or one for each)
            let films: Vec<Option<u64>> = if merge || objects.is_empty() { vec![None] } else { objects.keys().copied().map(Some).collect() };
            if films.len() > MOST_FILMS {
                bail!("{} objects, {MOST_FILMS} are the most that get a video each: join them", films.len());
            }
            for one in films {
                ctx.cancelled()?;
                let mut film = Film::new(ctx, "gray", (c.w, c.h), c.fps, None)?;
                let mut px = vec![0u8; w * h];
                for t in 0..frames {
                    px.fill(0);
                    for m in at.get(&t).into_iter().flatten().filter(|m| one.is_none_or(|k| m["object"].as_u64() == Some(k))) {
                        runs.set(m)?.for_each(|(a, b)| px[a..b].fill(255));
                    }
                    film.put(&px).await?;
                }
                out[1].push(Item::Video(Arc::new(film.finish().await?)));
            }
        }
        if ins.uses(3) {
            let mut film = Film::new(ctx, "rgba", (c.w, c.h), c.fps, Some(&c.src))?;
            let mut px = vec![0u8; w * h * 4];
            for t in 0..frames {
                px.fill(0);
                for m in at.get(&t).into_iter().flatten() {
                    let [r, g, b] = colour(m);
                    paint(&runs, m, w, &mut |i, edge| px[i * 4..i * 4 + 4].copy_from_slice(&[r, g, b, if edge { 255 } else { 115 }]))?;
                }
                film.put(&px).await?;
            }
            out[3].push(Item::Video(Arc::new(film.finish().await?)));
        }
        let _ = tokio::fs::remove_file(&c.src).await;
    }
    Ok(out)
}

/// The engine's runs (vision_io.h, Runs): u32 each.
pub(crate) struct Runs(Vec<u32>);

impl Runs {
    pub(crate) async fn read(path: PathBuf) -> Result<Self> {
        let r = tokio::task::spawn_blocking(move || -> Result<Vec<u32>> {
            let b = std::fs::read(&path)?;
            let _ = std::fs::remove_file(&path);
            Ok(b.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
        });
        Ok(Self(r.await?.context("the engine's masks cannot be read")?))
    }

    /// ... as they came.
    pub(crate) fn bytes(&self) -> Vec<u8> {
        self.0.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn of(&self, v: &Value) -> Result<&[u32]> {
        let (at, n) = (v["at"].as_u64().unwrap_or(0) as usize, v["runs"].as_u64().unwrap_or(0) as usize);
        self.0.get(at..at.saturating_add(n)).ok_or_else(|| anyhow!("the engine gave fewer runs than it said"))
    }

    /// The stretches of a mask that are set: (from, to) in pixels, row after row.
    pub(crate) fn set(&self, v: &Value) -> Result<impl Iterator<Item = (usize, usize)> + '_> {
        let n = v["w"].as_u64().unwrap_or(0) as usize * v["h"].as_u64().unwrap_or(0) as usize;
        let mut at = 0usize;
        Ok(self.of(v)?.iter().enumerate().filter_map(move |(i, len)| {
            let from = at.min(n);
            at += *len as usize;
            (i % 2 == 1).then_some((from, at.min(n)))
        }))
    }
}

/// A mask of the engine's list as the answer has it.
fn told(m: &Value, words: &[String]) -> Value {
    let mut o = json!({"object": m["object"], "score": m["score"], "box": m["box"]});
    if let Some(w) = m["word"].as_u64().and_then(|w| words.get(w as usize)) {
        o["words"] = json!(w);
    }
    if m["mark"].is_u64() {
        o["mark"] = m["mark"].clone();
    }
    o
}

fn colour(m: &Value) -> [u8; 3] {
    COLOURS[(m["object"].as_u64().unwrap_or(1).max(1) as usize - 1) % COLOURS.len()]
}

/// The pixels of a mask, and which of them lie at its edge.
fn paint(runs: &Runs, m: &Value, w: usize, f: &mut dyn FnMut(usize, bool)) -> Result<()> {
    let n = m["w"].as_u64().unwrap_or(0) as usize * m["h"].as_u64().unwrap_or(0) as usize;
    let mut on = vec![false; n];
    runs.set(m)?.for_each(|(a, b)| on[a..b].fill(true));
    let side = w.max(n / w.max(1));
    let wide = (side / 640).max(1);
    for i in (0..n).filter(|i| on[*i]) {
        let (x, y) = (i % w, i / w);
        // (towards the picture's border there is no edge)
        let edge = (1..=wide).any(|k| (x >= k && !on[i - k]) || (x + k < w && !on[i + k]) || (y >= k && !on[i - k * w]) || (i + k * w < n && !on[i + k * w]));
        f(i, edge);
    }
    Ok(())
}

/// A picture's masks (one of all, or one of each; none found: an empty one) and the picture with them on it.
fn picture(im: &RgbaImage, runs: &Runs, masks: &[Value], merge: bool, (want, over): (bool, bool)) -> Result<(Vec<Item>, Option<Item>)> {
    let (w, h) = im.dimensions();
    let grey = |of: &[Value]| -> Result<Item> {
        let mut px = vec![0u8; w as usize * h as usize];
        for m in of {
            if (m["w"].as_u64(), m["h"].as_u64()) != (Some(w.into()), Some(h.into())) {
                bail!("the engine's mask is of another size than the picture");
            }
            runs.set(m)?.for_each(|(a, b)| px[a..b].fill(255));
        }
        Ok(Item::File(made(images::encode_png_grey(w, h, &px)?, "image/png", w, h)))
    };
    let mut out = Vec::new();
    if want {
        if merge || masks.is_empty() {
            out.push(grey(masks)?);
        } else {
            for m in masks {
                out.push(grey(std::slice::from_ref(m))?);
            }
        }
    }
    if !over {
        return Ok((out, None));
    }
    let mut seen = im.clone();
    let px = seen.as_flat_samples_mut().samples;
    for m in masks {
        let c = colour(m);
        paint(runs, m, w as usize, &mut |i, edge| {
            for k in 0..3 {
                let p = &mut px[i * 4 + k];
                *p = if edge { c[k] } else { ((u32::from(*p) * 140 + u32::from(c[k]) * 115) / 255) as u8 };
            }
        })?;
    }
    let png = images::encode_png(&seen, &[]).map_err(|e| anyhow!("{e:#}"))?;
    Ok((out, Some(Item::File(made(png, "image/png", w, h)))))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_are_masks() {
        let r = Runs(vec![2, 3, 7, 12]);
        assert_eq!(r.set(&json!({"w": 4, "h": 3, "at": 0, "runs": 3})).unwrap().collect::<Vec<_>>(), [(2, 5)]);
        assert_eq!(r.set(&json!({"w": 4, "h": 3, "at": 3, "runs": 1})).unwrap().count(), 0, "an empty mask");
        assert!(r.set(&json!({"w": 1, "h": 1, "at": 2, "runs": 9})).is_err());
    }

    #[test]
    fn a_text_is_several_phrases() {
        assert_eq!(phrases("red car,  a dog\n\ndog，猫、 red  car ;"), ["red car", "a dog", "dog", "猫"]);
        assert!(phrases(" ,\n").is_empty());
    }

    #[test]
    fn what_is_asked_for_is_checked() {
        let e = |w: &str, m: Value, like: bool| check(w, &m, like).unwrap_err().to_string();
        assert_eq!(check("a, b", &Value::Null, false).unwrap(), ["a", "b"]);
        assert!(check("", &json!([{"x": 0.5, "y": 0.5}]), false).unwrap().is_empty());
        assert!(check("", &json!([{"box": [0.1, 0.1, 0.5, 0.5], "object": 2, "frame": 3}]), true).is_ok());
        assert!(e("", Value::Null, false).contains("what to look for"));
        assert!(e("", json!([{"x": 0.5, "y": 0.5, "keep": false}]), false).contains("what to look for"), "only what it is not");
        assert!(e("", json!([{"x": 0.5, "y": 0.5}]), true).contains("examples are boxes"));
        assert!(e("a", json!([{"x": 1.5, "y": 0.5}]), false).contains("0 to 1"));
        assert!(e("a", json!([{"box": [0.5, 0.1, 0.4, 0.5]}]), false).contains("0 to 1"));
        assert!(e("a", json!([{"x": 0.5, "y": 0.5, "object": 0}]), false).contains("from 1 on"));
        assert!(e("a", json!({"x": 0.5}), false).contains("a list"));
        assert!(e("a,b,c,d,e,f,g,h,i", Value::Null, false).contains("9 phrases"));
    }
}
