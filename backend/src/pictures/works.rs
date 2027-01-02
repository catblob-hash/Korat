//! The works on pictures, films and sounds that the crate asks for by name, and their numbers. None of them is about a model: what is done with which size, filter or rate is said with it.

use super::{Job, Kept, Thing};
use crate::graph::{Ctx, Item};
use crate::jobs::Output;
use crate::{exr, film, hdr, images, raw, square, vision};
use anyhow::{anyhow, bail, Context, Result};
use image::RgbaImage;
use serde::de::DeserializeOwned;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::Arc;

/// What a work made, and what is said of it.
pub type Made = (Option<Thing>, Value);

const NOTHING: Made = (None, Value::Null);

fn of<T: DeserializeOwned>(how: &Value) -> Result<T> {
    Ok(serde_json::from_value(how.clone())?)
}

fn path(how: &Value, k: &str) -> Result<PathBuf> {
    how[k].as_str().map(PathBuf::from).ok_or_else(|| anyhow!("no {k:?}"))
}

fn n(how: &Value, k: &str) -> Result<u64> {
    how[k].as_u64().ok_or_else(|| anyhow!("no {k:?}"))
}

fn size(how: &Value) -> Result<(u32, u32)> {
    Ok((n(how, "w")? as u32, n(how, "h")? as u32))
}

fn picture(on: &[Thing], i: usize) -> Result<&Arc<RgbaImage>> {
    match on.get(i) {
        Some(Thing::Picture(im)) => Ok(im),
        _ => bail!("no picture there"),
    }
}

/// A mask's weights; or a picture's bytes that are some (one the crate made by itself).
fn weights(on: &[Thing], i: usize) -> Result<(Arc<Vec<f32>>, u32, u32)> {
    match on.get(i) {
        Some(Thing::Weights(m, w, h)) => Ok((m.clone(), *w, *h)),
        Some(Thing::Picture(im)) => Ok((Arc::new(crate::pcm::floats(im.as_raw())), im.width(), im.height())),
        _ => bail!("no weights there"),
    }
}

fn drawn(im: RgbaImage) -> Made {
    let about = json!({"w": im.width(), "h": im.height()});
    (Some(Thing::Picture(Arc::new(im))), about)
}

fn made(o: Output) -> Made {
    let about = json!({"mime": o.mime});
    (Some(Thing::File(Item::File(Arc::new(o)))), about)
}

fn kept(p: PathBuf, mut about: Value) -> Made {
    about["path"] = json!(p);
    (Some(Thing::Kept(Arc::new(Kept(p)))), about)
}

fn sound_in(how: &Value) -> Result<Option<(PathBuf, u64)>> {
    let s = &how["sound"];
    if s.is_null() { Ok(None) } else { Ok(Some((path(s, "path")?, n(s, "rate")?))) }
}

/// Those that are done where they are asked for; none: not one of them.
pub(super) fn at_once(job: &Job, what: &str, on: &[Thing], how: &Value) -> Result<Option<Made>> {
    let small = |k: &str| how[k].as_f64().unwrap_or(0.0) as f32;
    Ok(Some(match what {
        // ---- values of the engine's, and notes of them
        "value" => {
            let name = how["name"].as_str().context("a value without a name")?;
            (Some(Thing::Value(crate::graph::value(&job.app, name.to_owned()))), Value::Null)
        }
        "notes" => (Some(Thing::Notes(Default::default())), Value::Null),
        "noted" | "note" => {
            let (Some(Thing::Notes(l)), Some(key)) = (on.first(), how["key"].as_str()) else { bail!("no notes there") };
            let mut l = l.lock().unwrap();
            if let Some(Thing::Value(v)) = on.get(1) {
                l.insert(key.to_owned(), v.clone());
                return Ok(Some(NOTHING));
            }
            match l.get(key) {
                Some(v) => (Some(Thing::Value(v.clone())), json!({"name": v.id})),
                None => NOTHING,
            }
        }
        // ---- pictures
        "scaled" => {
            let ((w, h), im) = (size(how)?, picture(on, 0)?);
            drawn(match how["how"].as_str() {
                Some("lanczos") => images::resize(im, w, h),
                Some("cubic") => images::resize_bicubic(im, w, h),
                Some("linear") => images::resize_bilinear(im, w, h),
                Some("nearest") => images::resize_nearest(im, w, h),
                o => bail!("a picture is not scaled by {o:?}"),
            })
        }
        "opaque" => drawn(images::opaque(picture(on, 0)?)),
        "cut" => {
            let ((w, h), im) = (size(how)?, picture(on, 0)?);
            drawn(image::imageops::crop_imm(&**im, n(how, "x")? as u32, n(how, "y")? as u32, w, h).to_image())
        }
        "laid" => {
            let mut im = (**picture(on, 0)?).clone();
            image::imageops::replace(&mut im, &**picture(on, 1)?, n(how, "x")? as i64, n(how, "y")? as i64);
            drawn(im)
        }
        "cut-out" => drawn(square::cut_out(picture(on, 0)?, picture(on, 1)?, (how["x"].as_f64().unwrap_or(0.0), how["y"].as_f64().unwrap_or(0.0)), how["step"].as_f64().unwrap_or(1.0), n(how, "n")? as u32)),
        "opened" => match on.first() {
            Some(Thing::File(Item::File(o))) => drawn(images::decode(&o.bytes)?),
            _ => bail!("no picture's file there"),
        },
        "raw" => {
            let (to, im) = (path(how, "path")?, picture(on, 0)?);
            if how["as"] == "rgb" {
                let rgb: Vec<u8> = im.pixels().flat_map(|p| [p[0], p[1], p[2]]).collect();
                let mut f = std::io::BufWriter::new(std::fs::File::create(&to)?);
                for _ in 0..n(how, "times")? {
                    std::io::Write::write_all(&mut f, &rgb)?;
                }
                std::io::Write::flush(&mut f)?;
            } else {
                images::write_raw(&to, im)?;
            }
            NOTHING
        }
        "read" => {
            let ((w, h), from) = (size(how)?, path(how, "path")?);
            let im = images::read_raw(&from, w, h)?;
            let _ = std::fs::remove_file(&from);
            drawn(im)
        }
        // ---- masks
        "weights" => {
            let (w, h) = size(how)?;
            (Some(Thing::Weights(Arc::new(images::mask_weights(picture(on, 0)?, w, h, small("grow"), small("blur"))), w, h)), json!({"w": w, "h": h}))
        }
        "tokens" => {
            let (m, w, h) = weights(on, 0)?;
            let cell = n(how, "cell")? as u32;
            let b = if cell == 1 { m.iter().map(|v| (v * 255.0).round() as u8).collect() } else { images::mask_tokens(&m, w, h, cell) };
            (Some(Thing::Bytes(Arc::new(b))), Value::Null)
        }
        "seen" => {
            let im = picture(on, 0)?;
            match images::seen_under(im, &weights(on, 1)?.0) {
                Some(im) => drawn(im),
                None => (Some(Thing::Picture(im.clone())), json!({"w": im.width(), "h": im.height()})),
            }
        }
        "composite" => {
            let mut im = (**picture(on, 0)?).clone();
            images::composite(&mut im, picture(on, 1)?, &weights(on, 2)?.0);
            drawn(im)
        }
        "unedited" => {
            let (im, reference) = (picture(on, 0)?, picture(on, 1)?);
            let (w, h) = im.dimensions();
            let keep = on.get(2).map(|_| picture(on, 2)).transpose()?.map(|m| images::mask_weights(m, w, h, 0.0, 0.0).iter().map(|v| *v > 0.5).collect::<Vec<bool>>());
            let o = images::Snapback { threshold: small("threshold"), blur: small("blur"), feather: small("feather"), shade_match: how["shade_match"] == true };
            drawn(images::snapback(im, reference, keep.as_deref(), &o))
        }
        // ---- files of raw frames
        "kept" => {
            let name = how["name"].as_str().context("a file without a name")?.replace(['/', '\\'], "_");
            kept(job.app.inst().scratch().join(name), json!({}))
        }
        "working" => {
            let from = path(how, "from")?;
            hdr::to_working(&from, &path(how, "to")?)?;
            let _ = std::fs::remove_file(from);
            NOTHING
        }
        "blend" => {
            let (w, h) = size(how)?;
            crate::blend::into(&path(how, "made")?, &path(how, "source")?, &path(how, "mask")?, (w as usize, h as usize), n(how, "frames")? as usize)?;
            NOTHING
        }
        "front-off" => {
            raw::front_off(&path(how, "path")?, n(how, "bytes")?)?;
            NOTHING
        }
        "halved" => (None, json!({"frames": raw::halved(&path(how, "path")?, n(how, "one")? as usize, n(how, "frames")?)?})),
        "copied" => (None, json!({"bytes": std::fs::copy(path(how, "from")?, path(how, "to")?)?})),
        "painted" => {
            raw::painted(&path(how, "rgb")?, &path(how, "mask")?, of(&how["colour"])?, &path(how, "to")?)?;
            NOTHING
        }
        "masks" => {
            raw::masks(&path(how, "rgb")?, &path(how, "least")?, &path(how, "to")?)?;
            NOTHING
        }
        "marked" => {
            raw::marked(runs(on)?, of(how)?)?;
            NOTHING
        }
        "inside" => (None, json!({"boxes": square::inside(runs(on)?, of(how)?)?})),
        "square-back" => (None, json!({"off": square::back(&of(how)?)?})),
        // ---- scene light
        "is-scene" => (None, json!({"yes": matches!(on.first(), Some(Thing::File(it)) if exr::is_scene(it))})),
        "scene-frames" => {
            let Some(Thing::Scene(s)) = on.first() else { bail!("no scene there") };
            s.frames(&of::<Vec<u64>>(&how["picks"])?, size(how)?, &path(how, "to")?)?;
            NOTHING
        }
        "hdr" => {
            let ((w, h), to, s) = (size(how)?, path(how, "path")?, sound_in(how)?);
            hdr::video(&path(how, "frames")?, (w, h), n(how, "count")? as u32, n(how, "fps")?, s.as_ref().map(|s| (s.0.as_path(), s.1)), &to, &how["about"].to_string())?;
            made(Output { bytes: std::fs::read(&to)?, mime: "video/mp4", width: w, height: h, seed: 0, timings: how["timings"].clone(), params: how["about"].clone() })
        }
        "exr" => {
            let (w, h) = size(how)?;
            let bytes = hdr::exr(&path(how, "frames")?, (w, h), n(how, "count")? as u32, n(how, "fps")?, &path(how, "folder")?)?;
            made(Output { bytes, mime: "application/zip", width: w, height: h, seed: 0, timings: how["timings"].clone(), params: how["about"].clone() })
        }
        _ => return Ok(None),
    }))
}

fn runs(on: &[Thing]) -> Result<&vision::segment::Runs> {
    match on.first() {
        Some(Thing::Runs(r)) => Ok(r),
        _ => bail!("no masks there"),
    }
}

/// Those that wait for a program or the engine: they go when the job does.
pub(super) async fn waited_for(ctx: &Ctx<'_>, what: &str, on: &[Thing], how: Value) -> Result<Made> {
    let how = &how;
    let given = || match on.first() {
        Some(Thing::File(it)) => Ok(it),
        _ => Err(anyhow!("no file there")),
    };
    Ok(match what {
        "h264" => drawn(raw::compressed(picture(on, 0)?, n(how, "crf")? as u32, ctx.scratch).await?),
        // ---- films and sounds that came
        "film" => {
            let c = film::opened(given()?, path(how, "path")?).await?;
            let about = json!({"w": c.w, "h": c.h, "frames": c.frames, "fps": c.fps});
            kept(c.src, about)
        }
        "saved" => kept(raw::save(given()?, how["what"].as_str().unwrap_or("the file"), path(how, "path")?).await?, json!({})),
        "frames" => {
            raw::frames(of(how)?).await?;
            NOTHING
        }
        "scene" => {
            let s = exr::open(ctx, given()?, path(how, "path")?).await?;
            let about = json!({"w": s.w, "h": s.h, "n": s.n, "path": how["path"]});
            (Some(Thing::Scene(Arc::new(s))), about)
        }
        "has-sound" => (None, json!({"yes": raw::has_sound(&path(how, "path")?).await})),
        "seconds" => (None, json!({"seconds": crate::media::seconds(&path(how, "path")?, how["what"].as_str().unwrap_or("the sound")).await?})),
        "sound" => (None, json!({"samples": raw::track(of(how)?).await?})),
        "sound-from" => (None, json!({"yes": raw::sound_from(&path(how, "path")?, how["start"].as_f64().unwrap_or(0.0), &path(how, "to")?).await})),
        "room" => kept(raw::room(ctx, path(how, "path")?, n(how, "bytes")?).await?, json!({})),
        // ---- films and sounds that are made
        "muxed" => {
            let ((w, h), s) = (size(how)?, sound_in(how)?);
            let bytes = crate::jobs::mux_video(&path(how, "rgb")?, s.as_ref().map(|s| (s.0.as_path(), s.1)), &path(how, "path")?, w, h, n(how, "frames")?, n(how, "fps")?, false, &how["about"]).await?;
            made(Output { bytes, mime: "video/mp4", width: w, height: h, seed: 0, timings: how["timings"].clone(), params: how["about"].clone() })
        }
        "wav" => made(raw::wav(&path(how, "path")?, n(how, "rate")?, n(how, "skip")?, how["timings"].clone()).await?),
        "film-of" => made(raw::made(of(how)?).await?),
        "layered" => {
            raw::layered(of(how)?).await?;
            NOTHING
        }
        "squares" => {
            square::squares(of(how)?).await?;
            NOTHING
        }
        // ---- what is where: the vision model's to say (vision.rs)
        "finder" => {
            vision::finder(ctx, "segment-video").await?;
            NOTHING
        }
        "finds" => (None, json!({"count": vision::segment::phrases(how["words"].as_str().unwrap_or("")).len()})),
        "find" => find(ctx, on, how).await?,
        w => bail!("there is no work {w:?}"),
    })
}

async fn find(ctx: &Ctx<'_>, on: &[Thing], how: &Value) -> Result<Made> {
    let mut cmd = vision::finder(ctx, "segment-video").await?;
    let words = vision::segment::phrases(how["words"].as_str().unwrap_or("")).iter().map(|w| Ok(json!({"tokens": crate::clip::tokens(w)?}))).collect::<Result<Vec<_>>>()?;
    let to = path(how, "masks")?;
    (cmd["words"], cmd["score"], cmd["output"]) = (json!(words), json!(0.5), json!(to));
    if how["video"].is_null() {
        let (im, f) = (picture(on, 0)?, path(how, "picture")?);
        images::write_raw(&f, im)?;
        cmd["images"] = json!([{"path": f, "w": im.width(), "h": im.height()}]);
    } else {
        cmd["video"] = how["video"].clone();
    }
    let done = ctx.engine(cmd).await?;
    Ok((Some(Thing::Runs(Arc::new(vision::segment::Runs::read(to.clone()).await?))), json!({"masks": done["masks"], "path": to})))
}
