//! Into the folders and out of them: Load Folder, and Save, the one node that saves, as Preview is the one that shows. Save takes every
//! kind of thing and offers the options of the kind that is wired to it ([`refresh`]). Each kind has a format option of its own: another
//! kind on the wire shows another option, and none ever holds a value of another's.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use image::{ExtendedColorType, Rgb, RgbImage, RgbaImage};
use serde_json::Value;

use super::local::{Dirs, LocalOut, Nums, Shown, cyc, ffmpeg, num_of, picture, str_of, texts_at};
use super::{Data, Params, Px, Ty, n_media, n_mesh};
use crate::outputs;

/// A file's own format: it is copied.
pub const AS_IS: &str = "原格式";
/// The pictures in one file that moves.
const MOVING: &[&str] = &["gif", "apng", "webp 动图"];
pub const VIDEOS: &[&str] = &[AS_IS, "mp4", "webm", "mkv", "mov"];
pub const AUDIOS: &[&str] = &[AS_IS, "flac", "wav", "mp3", "opus"];
pub const TEXTS: &[&str] = &["txt", "md", "csv", "json"];
/// The floats of an EXR.
pub const DEPTHS: &[&str] = &["16 位浮点", "32 位浮点"];
/// A new number each time, or the same names again.
pub const EXISTS: &[&str] = &["自动编号", "覆盖"];

/// The most pictures shown on the node.
const SHOWN: usize = 64;

// ---------------------------------------------------------------- save

/// The names a run's files get.
struct Names<'a> {
    outputs: &'a Path,
    /// How many have this prefix already, where they are written over.
    used: HashMap<String, usize>,
}

impl Names<'_> {
    /// Where the next file goes: a prefix left empty is the kind's `own`.
    fn next(&mut self, p: &Params, own: &str, ext: &str) -> PathBuf {
        let prefix = Some(str_of(p, "prefix")).filter(|x| !x.trim().is_empty()).unwrap_or_else(|| own.to_owned());
        if str_of(p, "exists") != EXISTS[1] {
            return outputs::next_output(self.outputs, &prefix, ext);
        }
        let k = self.used.entry(prefix.clone()).or_default();
        *k += 1;
        outputs::same_output(self.outputs, &prefix, *k - 1, ext)
    }
}

fn written(to: &Path, b: &[u8]) -> Result<(), String> {
    std::fs::write(to, b).map_err(|e| format!("没能保存：{e}"))
}

/// A file as it is, elsewhere (one saved over itself stays as it is).
pub(super) fn copied(from: &Path, to: &Path) -> Result<(), String> {
    if to.exists() && from.canonicalize().ok() == to.canonicalize().ok() {
        return Ok(());
    }
    std::fs::copy(from, to).map(|_| ()).map_err(|e| format!("没能保存：{e}"))
}

/// What was made beside goes where it is to be: what ffmpeg could not finish is never in the outputs folder.
fn moved(from: &Path, to: &Path) -> Result<(), String> {
    std::fs::rename(from, to).or_else(|_| std::fs::copy(from, to).and_then(|_| std::fs::remove_file(from))).map_err(|e| format!("没能保存：{e}"))
}

fn ending(path: &Path, or: &str) -> String {
    path.extension().map_or_else(|| or.to_owned(), |e| e.to_string_lossy().to_ascii_lowercase())
}

pub(super) fn save(nums: &Nums, ins: &[Option<Data>], dirs: &Dirs) -> Result<LocalOut, String> {
    let given = ins.first().cloned().flatten().filter(|d| d.len() > 0).ok_or("什么都没接进来")?;
    let given = match given {
        d @ Data::Mask(_) => d.convert(Ty::Image),
        d @ (Data::Number(_) | Data::Bool(_)) => d.convert(Ty::Text),
        d => Some(d),
    };
    let given = given.ok_or("什么都没接进来")?;
    let captions = texts_at(ins, 1).filter(|t| !t.is_empty());
    let mut names = Names { outputs: &dirs.outputs, used: HashMap::new() };
    let mut o = LocalOut { outs: Vec::new(), shown: Vec::new(), texts: Vec::new() };
    let count = given.len().max(nums.len());
    let caption = |file: &Path, k: usize| captions.as_ref().map_or(Ok(()), |t| written(&file.with_extension("txt"), cyc(t, k).as_bytes()));
    let there = |file: &Path| if file.exists() { Ok(()) } else { Err(format!("找不到 {}", file.display())) };
    match given {
        Data::Image(v) if MOVING.contains(&str_of(&nums.params(0), "image_format").as_str()) => {
            let p = nums.params(0);
            let (first, frames) = (v[0].to_rgba(), v.iter().map(Px::to_rgba).collect::<Vec<_>>());
            let (w, h) = first.dimensions();
            let frames: Vec<RgbaImage> = frames.into_iter().map(|i| if i.dimensions() == (w, h) { i } else { crate::ops::scale(&i, crate::ops::method("bilinear"), w, h, true) }).collect();
            let fps = num_of(&p, "fps").max(0.01);
            let (bytes, ext) = match str_of(&p, "image_format").as_str() {
                "gif" => (gif(&frames, fps)?, "gif"),
                "apng" => (apng(&frames, fps)?, "png"),
                _ => (webp(&frames, Some(fps), num_of(&p, "webp_quality"), dirs)?, "webp"),
            };
            let to = names.next(&p, "Korat", ext);
            written(&to, &crate::origin::with(bytes, dirs.origin.as_deref()))?;
            if let Some(t) = &captions {
                written(&to.with_extension("txt"), t.join("\n").as_bytes())?;
            }
            o.shown.push(picture(&first, Some(to), None));
        }
        Data::Image(v) => {
            for k in 0..count {
                let p = nums.params(k);
                let format = str_of(&p, "image_format");
                if matches!(format.as_str(), "exr" | "hdr") {
                    // (in 8 bits: the light it shows)
                    let l = cyc(&v, k).img().light(1.0);
                    let bytes = if format == "exr" { l.exr(str_of(&p, "exr_depth") == DEPTHS[1])? } else { l.hdr()? };
                    let to = names.next(&p, "Korat", &format);
                    written(&to, &bytes)?;
                    caption(&to, k)?;
                    if o.shown.len() < SHOWN {
                        o.shown.push(picture(&cyc(&v, k).to_rgba(), Some(to), None));
                    }
                    continue;
                }
                let img = cyc(&v, k).to_rgba();
                let (bytes, ext) = match format.as_str() {
                    "jpg" => (jpg(&img, num_of(&p, "jpg_quality"))?, "jpg"),
                    "webp" => (webp(std::slice::from_ref(&img), None, num_of(&p, "webp_quality"), dirs)?, "webp"),
                    _ => (crate::imgops::png_rgba(img.width(), img.height(), img.as_raw()), "png"),
                };
                let bytes = crate::origin::with(bytes, dirs.origin.as_deref());
                let to = names.next(&p, "Korat", ext);
                written(&to, &bytes)?;
                caption(&to, k)?;
                if o.shown.len() < SHOWN {
                    o.shown.push(picture(&img, Some(to), (ext == "png").then_some(bytes)));
                }
            }
        }
        Data::Video(v) => {
            for k in 0..count {
                let (p, from) = (nums.params(k), &cyc(&v, k).0);
                there(from)?;
                let own = ending(from, "mp4");
                let ext = Some(str_of(&p, "video_format")).filter(|f| VIDEOS[1..].contains(&f.as_str())).unwrap_or_else(|| own.clone());
                let codec = str_of(&p, &format!("{ext}_codec"));
                let as_it_is = ext == own && (str_of(&p, "video_format") != ext || !["h264", "av1", "vp9", "prores"].contains(&codec.as_str()));
                let to = if as_it_is {
                    let to = names.next(&p, "video/Korat", &ext);
                    copied(from, &to)?;
                    to
                } else {
                    let made = outputs::next_temp(&dirs.temp, &ext);
                    n_media::save_video(&n_media::need_ffmpeg()?, from, &made, &ext, &codec, num_of(&p, "crf"))?;
                    let to = names.next(&p, "video/Korat", &ext);
                    moved(&made, &to)?;
                    to
                };
                dirs.mark(&to);
                caption(&to, k)?;
                o.shown.push(Shown::Video(to));
            }
        }
        Data::Audio(v) => {
            for k in 0..count {
                let (p, from) = (nums.params(k), &cyc(&v, k).0);
                there(from)?;
                let own = ending(from, "wav");
                let ext = Some(str_of(&p, "audio_format")).filter(|f| AUDIOS[1..].contains(&f.as_str())).unwrap_or_else(|| own.clone());
                // (one that loses nothing is not written anew; the others are asked for in a quality)
                let as_it_is = ext == own && (str_of(&p, "audio_format") != ext || matches!(ext.as_str(), "flac" | "wav"));
                let to = if as_it_is {
                    let to = names.next(&p, "audio/Korat", &ext);
                    copied(from, &to)?;
                    to
                } else {
                    let made = outputs::next_temp(&dirs.temp, &ext);
                    let mut c = crate::proc::command(n_media::need_ffmpeg()?);
                    c.args(["-v", "error", "-nostdin", "-y"]).arg("-i").arg(from).args(sound_args(&ext, &str_of(&p, "mp3_quality"), &str_of(&p, "opus_quality"))).arg(&made);
                    n_media::run_ffmpeg(c, "保存音频")?;
                    let to = names.next(&p, "audio/Korat", &ext);
                    moved(&made, &to)?;
                    to
                };
                dirs.mark(&to);
                caption(&to, k)?;
                o.shown.push(Shown::Video(to));
            }
        }
        Data::Text(v) => {
            for k in 0..count {
                let (p, t) = (nums.params(k), cyc(&v, k));
                let ext = Some(str_of(&p, "text_format")).filter(|f| TEXTS.contains(&f.as_str())).unwrap_or_else(|| TEXTS[0].to_owned());
                // (JSON that can be read is laid out)
                let laid = (ext == "json").then(|| serde_json::from_str::<Value>(t).ok().and_then(|v| serde_json::to_string_pretty(&v).ok())).flatten();
                let to = names.next(&p, "Korat", &ext);
                std::fs::write(&to, laid.as_ref().unwrap_or(t)).map_err(|e| format!("没能保存文本：{e}"))?;
            }
            o.texts = v;
        }
        Data::Files(Ty::Mesh, v) => {
            for k in 0..count {
                let (p, from) = (nums.params(k), &cyc(&v, k).0);
                there(from)?;
                let to = n_mesh::save(from, &str_of(&p, "mesh_format"), &mut |ext| names.next(&p, "3d/Korat", ext))?;
                dirs.mark(&to);
                o.shown.push(Shown::File(Ty::Mesh, to));
            }
        }
        Data::Files(t, v) => {
            for k in 0..count {
                let (p, from) = (nums.params(k), &cyc(&v, k).0);
                there(from)?;
                let to = names.next(&p, "Korat", &ending(from, "bin"));
                copied(from, &to)?;
                dirs.mark(&to);
                o.shown.push(Shown::File(t, to));
            }
        }
        other => return Err(format!("{}存不成文件", other.ty().name())),
    }
    outputs::touch();
    Ok(o)
}

// ---------------------------------------------------------------- pictures

/// A JPEG: what is see-through is on white.
fn jpg(img: &RgbaImage, quality: f64) -> Result<Vec<u8>, String> {
    let flat = RgbImage::from_fn(img.width(), img.height(), |x, y| {
        let p = img.get_pixel(x, y);
        let a = u32::from(p[3]);
        Rgb([p[0], p[1], p[2]].map(|c| ((u32::from(c) * a + 255 * (255 - a) + 127) / 255) as u8))
    });
    let mut b = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut b, quality.clamp(1.0, 100.0) as u8).encode_image(&flat).map_err(|e| format!("没能保存：{e}"))?;
    Ok(b)
}

/// A WebP of a picture, or of several that move (`fps`). At quality 100 nothing is lost.
fn webp(frames: &[RgbaImage], fps: Option<f64>, quality: f64, dirs: &Dirs) -> Result<Vec<u8>, String> {
    let (w, h) = frames[0].dimensions();
    if w.max(h) > 16383 {
        return Err(format!("WebP 最大 16383 × 16383 像素，这张是 {w} × {h}"));
    }
    if quality >= 100.0 && fps.is_none() {
        let mut b = Vec::new();
        image::codecs::webp::WebPEncoder::new_lossless(&mut b).encode(frames[0].as_raw(), w, h, ExtendedColorType::Rgba8).map_err(|e| format!("没能保存：{e}"))?;
        return Ok(b);
    }
    let bin = ffmpeg().ok_or(if fps.is_some() { "存 WebP 动图要 ffmpeg：装上它（如 brew install ffmpeg），或换成 gif、apng" } else { "存有损的 WebP 要 ffmpeg：装上它（如 brew install ffmpeg），或把质量设成 100" })?;
    let made = outputs::next_temp(&dirs.temp, "webp");
    let mut c = crate::proc::command(bin);
    c.args(webp_args((w, h), fps, quality)).arg(&made);
    n_media::run_fed(c, "保存 WebP", frames.len(), &|i| frames[i].clone())?;
    let b = std::fs::read(&made).map_err(|e| format!("读不了 {}：{e}", made.display()));
    let _ = std::fs::remove_file(&made);
    b
}

fn webp_args((w, h): (u32, u32), fps: Option<f64>, quality: f64) -> Vec<String> {
    let lossless = quality >= 100.0;
    let mut v = n_media::raw_input((w, h), fps.unwrap_or(1.0));
    v.extend(["-c:v", if fps.is_some() { "libwebp_anim" } else { "libwebp" }].map(str::to_owned));
    if fps.is_some() {
        v.extend(["-loop", "0"].map(str::to_owned));
    }
    // (without loss the quality is how hard it is packed)
    v.extend(["-lossless", if lossless { "1" } else { "0" }, "-quality", &format!("{}", if lossless { 75.0 } else { quality.max(0.0).round() }), "-compression_level", "4", "-pix_fmt", "bgra"].map(str::to_owned));
    v
}

/// How long each frame of a GIF stands, in hundredths of a second: which picture, how long. Players take no less than two (one or none they
/// play slowly), so of more than 50 a second some are left out, and it lasts as long.
fn gif_times(count: usize, fps: f64) -> Vec<(usize, u16)> {
    let (mut v, mut at) = (Vec::new(), 0i64);
    for i in 0..count {
        let end = ((i + 1) as f64 * 100.0 / fps).round() as i64;
        if end - at >= 2 || i + 1 == count && v.is_empty() {
            v.push((i, (end - at).clamp(2, i64::from(u16::MAX)) as u16));
            at = end;
        }
    }
    v
}

/// A GIF that goes round, each frame with its own 256 colours; a pixel is seen through or it is not.
fn gif(frames: &[RgbaImage], fps: f64) -> Result<Vec<u8>, String> {
    let (w, h) = frames[0].dimensions();
    let (Ok(gw), Ok(gh)) = (u16::try_from(w), u16::try_from(h)) else { return Err(format!("GIF 最大 65535 × 65535 像素，这张是 {w} × {h}")) };
    let times = gif_times(frames.len(), fps);
    let made = crate::mesh::raster::each(times.len(), |k| {
        let (i, long) = times[k];
        let mut px = frames[i].as_raw().clone();
        px.chunks_exact_mut(4).for_each(|p| if p[3] < 128 { p.fill(0) } else { p[3] = 255 });
        let seen_through = px.chunks_exact(4).any(|p| p[3] == 0);
        let mut f = ::gif::Frame::from_rgba_speed(gw, gh, &mut px, 10);
        f.delay = long;
        // (what is seen through shows what was there before, were it not taken away)
        f.dispose = if seen_through { ::gif::DisposalMethod::Background } else { ::gif::DisposalMethod::Keep };
        f
    });
    let bad = |e: ::gif::EncodingError| format!("没能保存：{e}");
    let mut b = Vec::new();
    let mut to = ::gif::Encoder::new(&mut b, gw, gh, &[]).map_err(bad)?;
    to.set_repeat(::gif::Repeat::Infinite).map_err(bad)?;
    for f in &made {
        to.write_frame(f).map_err(bad)?;
    }
    drop(to);
    Ok(b)
}

fn apng(frames: &[RgbaImage], fps: f64) -> Result<Vec<u8>, String> {
    let (w, h) = frames[0].dimensions();
    let bad = |e: ::png::EncodingError| format!("没能保存：{e}");
    let mut b = Vec::new();
    let mut to = ::png::Encoder::new(&mut b, w, h);
    to.set_color(::png::ColorType::Rgba);
    to.set_depth(::png::BitDepth::Eight);
    if frames.len() > 1 {
        to.set_animated(frames.len() as u32, 0).map_err(bad)?;
        // (a fraction of two short numbers: hundredths of a rate)
        to.set_frame_delay(100, (fps * 100.0).round().clamp(1.0, 65535.0) as u16).map_err(bad)?;
    }
    let mut to = to.write_header().map_err(bad)?;
    for f in frames {
        to.write_image_data(f.as_raw()).map_err(bad)?;
    }
    to.finish().map_err(bad)?;
    Ok(b)
}

fn sound_args(ext: &str, mp3: &str, opus: &str) -> Vec<String> {
    let v: Vec<&str> = match ext {
        "mp3" if mp3 == "V0" => vec!["-c:a", "libmp3lame", "-q:a", "0"],
        "mp3" => vec!["-c:a", "libmp3lame", "-b:a", mp3],
        // (it takes 8, 12, 16, 24 or 48 kHz: libopus picks)
        "opus" => vec!["-c:a", "libopus", "-b:a", opus],
        "wav" => vec!["-c:a", "pcm_s24le"],
        _ => vec!["-c:a", "flac"],
    };
    std::iter::once("-vn").chain(v).map(str::to_owned).collect()
}

// ---------------------------------------------------------------- load folder

/// The pictures of a folder of the inputs folder (and of its "N_name" folders, N times: kohya's layout), each with the text of the .txt of
/// its name ("" without one).
pub(super) fn load_folder(inputs: &Path, folder: &str) -> Result<LocalOut, String> {
    if folder.trim().is_empty() {
        return Err("选一个文件夹（输入文件夹里的子文件夹）".into());
    }
    let dir = inputs.join(folder);
    if !dir.starts_with(inputs) || folder.contains("..") {
        return Err(format!("文件夹「{folder}」不在输入文件夹里"));
    }
    let list = |d: &Path| -> Vec<PathBuf> {
        let mut v: Vec<PathBuf> = std::fs::read_dir(d).map(|r| r.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| !p.file_name().is_some_and(|n| n.to_string_lossy().starts_with('.'))).collect()).unwrap_or_default();
        v.sort();
        v
    };
    let mut files = Vec::new();
    for p in list(&dir) {
        if super::is_image(&p) {
            files.push(p);
        } else if p.is_dir() {
            let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            let head = name.split('_').next().unwrap_or("");
            let repeat = if !head.is_empty() && head.chars().all(|c| c.is_ascii_digit()) { head.parse().unwrap_or(1) } else { 1 };
            let inner: Vec<PathBuf> = list(&p).into_iter().filter(|f| super::is_image(f)).collect();
            for _ in 0..repeat {
                files.extend(inner.iter().cloned());
            }
        }
    }
    if files.is_empty() {
        return Err(format!("{} 里没有图", dir.display()));
    }
    // (one that comes several times is read once)
    let mut read: HashMap<&PathBuf, (Px, String)> = HashMap::new();
    let (mut imgs, mut texts) = (Vec::new(), Vec::new());
    for f in &files {
        if !read.contains_key(f) {
            let img = std::fs::read(f).map_err(|e| e.to_string()).and_then(|b| crate::decode::open(&b)).map_err(|e| format!("读不了 {}：{e}", f.display()))?;
            read.insert(f, (Px::of_img(img), std::fs::read_to_string(f.with_extension("txt")).map(|t| t.trim().to_owned()).unwrap_or_default()));
        }
        let (img, text) = &read[f];
        imgs.push(img.clone());
        texts.push(text.clone());
    }
    Ok(LocalOut { outs: vec![Some(Data::Image(imgs)), Some(Data::Text(texts))], shown: Vec::new(), texts: Vec::new() })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::app::App;
    use crate::graph::local::run_local;
    use crate::graph::tests::demo_app;
    use crate::graph::{Do, Op, Src, W, def, geom, op_of, port, refresh_families, set_param};

    fn dirs() -> Dirs {
        let d = std::env::temp_dir().join(format!("korat-save-{}-{}", std::process::id(), fastrand::u64(..)));
        Dirs { outputs: d.join("output"), temp: d.join("temp"), inputs: d.join("input"), origin: None }
    }

    fn params(kv: &[(&str, Value)]) -> Params {
        def(Do::SaveAny).widgets.iter().map(|w| (w.key().to_owned(), w.default_value())).chain(kv.iter().map(|(k, v)| ((*k).to_owned(), v.clone()))).collect()
    }

    fn save(kv: &[(&str, Value)], what: Data, caption: Option<Vec<&str>>, d: &Dirs) -> Result<LocalOut, String> {
        run_local(Do::SaveAny, &params(kv), &[Some(what), caption.map(|t| Data::Text(t.into_iter().map(str::to_owned).collect()))], Default::default(), d)
    }

    /// The files under a folder, by their names from it.
    fn files(dir: &Path) -> Vec<String> {
        let mut v = Vec::new();
        for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            if e.path().is_dir() { v.extend(files(&e.path()).into_iter().map(|f| format!("{name}/{f}"))) } else { v.push(name) }
        }
        v.sort();
        v
    }

    fn pictures(n: u32) -> Data {
        Data::Image((0..n).map(|i| Px::rgba(RgbaImage::from_fn(12 + i, 9, |x, y| image::Rgba([(x * 20) as u8, (y * 25) as u8, (i * 60) as u8, if x < 3 { 0 } else { 255 }])))).collect())
    }

    #[test]
    fn pictures_in_every_format() {
        let d = dirs();
        let Data::Image(v) = pictures(3) else { panic!() };
        let read = |f: &str| image::open(d.outputs.join(f)).unwrap().to_rgba8();
        let o = save(&[], pictures(3), Some(vec!["a", "b"]), &d).unwrap();
        assert_eq!(o.shown.len(), 3);
        assert_eq!(files(&d.outputs), ["Korat_00001_.png", "Korat_00001_.txt", "Korat_00002_.png", "Korat_00002_.txt", "Korat_00003_.png", "Korat_00003_.txt"]);
        assert_eq!((read("Korat_00002_.png"), std::fs::read_to_string(d.outputs.join("Korat_00003_.txt")).unwrap()), (v[1].to_rgba(), "a".into()), "the shorter list goes round");
        // (nothing lost at 100, on white where there is no seeing through)
        save(&[("image_format", json!("webp")), ("webp_quality", json!(100)), ("prefix", json!("w"))], pictures(1), None, &d).unwrap();
        assert_eq!(read("w_00001_.webp"), v[0].to_rgba());
        save(&[("image_format", json!("jpg")), ("jpg_quality", json!(100)), ("prefix", json!("j"))], pictures(1), None, &d).unwrap();
        let j = read("j_00001_.jpg");
        assert!(j.get_pixel(0, 4).0.iter().all(|c| *c > 245) && j.get_pixel(11, 8).0.iter().zip([220u8, 200, 0, 255]).all(|(a, b)| a.abs_diff(b) < 25), "{:?} {:?}", j.get_pixel(0, 4), j.get_pixel(11, 8));
        // (a mask is a grey picture, a number a text)
        let mask = Data::Mask(vec![Px::gray(image::GrayImage::from_pixel(4, 4, image::Luma([90])))]);
        save(&[("prefix", json!("m"))], mask, None, &d).unwrap();
        assert_eq!(read("m_00001_.png").get_pixel(1, 1).0, [90, 90, 90, 255]);
        save(&[("prefix", json!("n")), ("text_format", json!("md"))], Data::Number(vec![2.5]), None, &d).unwrap();
        assert_eq!(std::fs::read_to_string(d.outputs.join("n_00001_.md")).unwrap(), "2.5");
        let _ = std::fs::remove_dir_all(d.outputs.parent().unwrap());
    }

    /// A GIF and an APNG of pictures of several sizes: all of the first one's, in their time, one's see-through part not showing the one before.
    #[test]
    fn pictures_that_move() {
        use image::AnimationDecoder;
        let d = dirs();
        for f in ["gif", "apng"] {
            let o = save(&[("image_format", json!(f)), ("fps", json!(10)), ("prefix", json!(f))], pictures(3), Some(vec!["x", "y"]), &d).unwrap();
            assert_eq!(o.shown.len(), 1);
        }
        assert_eq!(files(&d.outputs), ["apng_00001_.png", "apng_00001_.txt", "gif_00001_.gif", "gif_00001_.txt"]);
        let b = std::fs::read(d.outputs.join("gif_00001_.gif")).unwrap();
        let g = image::codecs::gif::GifDecoder::new(std::io::Cursor::new(&b)).unwrap().into_frames().collect_frames().unwrap();
        assert_eq!(g.iter().map(|f| f.delay().numer_denom_ms()).collect::<Vec<_>>(), [(100, 1); 3]);
        assert!(g.iter().all(|f| f.buffer().dimensions() == (12, 9) && f.buffer().get_pixel(0, 0)[3] == 0 && f.buffer().get_pixel(8, 5)[3] == 255));
        let b = std::fs::read(d.outputs.join("apng_00001_.png")).unwrap();
        let a = image::codecs::png::PngDecoder::new(std::io::Cursor::new(&b)).unwrap().apng().unwrap().into_frames().collect_frames().unwrap();
        let Data::Image(v) = pictures(1) else { panic!() };
        assert_eq!((a.len(), a[0].delay().numer_denom_ms(), a[0].buffer()), (3, (100, 1), &v[0].to_rgba()));
        // (as long as its frames say, and never shorter than players take)
        assert_eq!(gif_times(4, 30.0), [(0, 3), (1, 4), (2, 3), (3, 3)]);
        let fast = gif_times(120, 120.0);
        assert!(fast.iter().all(|t| t.1 >= 2) && fast.iter().map(|t| i32::from(t.1)).sum::<i32>().abs_diff(100) <= 1, "{fast:?}");
        assert_eq!((gif_times(1, 1000.0), gif_times(1, 0.001)), (vec![(0, 2)], vec![(0, 65535)]));
        // ---- (what ffmpeg is asked for)
        assert_eq!(webp_args((8, 6), None, 80.0)[13..], ["-c:v", "libwebp", "-lossless", "0", "-quality", "80", "-compression_level", "4", "-pix_fmt", "bgra"]);
        assert_eq!(webp_args((8, 6), Some(6.0), 100.0)[10..], ["6", "-i", "-", "-c:v", "libwebp_anim", "-loop", "0", "-lossless", "1", "-quality", "75", "-compression_level", "4", "-pix_fmt", "bgra"]);
        let _ = std::fs::remove_dir_all(d.outputs.parent().unwrap());
    }

    /// The names: a number each time, or the same ones again; a folder in the prefix; a prefix from a list, one a thing.
    #[test]
    fn names_go_on_or_are_the_same_again() {
        let d = dirs();
        for _ in 0..2 {
            save(&[("prefix", json!("set/cat")), ("exists", json!("覆盖"))], pictures(2), Some(vec!["one", "two"]), &d).unwrap();
        }
        assert_eq!(files(&d.outputs), ["set/cat_00000.png", "set/cat_00000.txt", "set/cat_00001.png", "set/cat_00001.txt"]);
        let mut ins = vec![Some(pictures(3))];
        ins.resize(def(Do::SaveAny).inputs.len(), None);
        ins[crate::graph::widget_input(Do::SaveAny, "prefix").unwrap()] = Some(Data::Text(vec!["a".into(), "b".into()]));
        run_local(Do::SaveAny, &params(&[("exists", json!("覆盖"))]), &ins, Default::default(), &d).unwrap();
        assert_eq!(files(&d.outputs)[..3], ["a_00000.png", "a_00001.png", "b_00000.png"]);
        // (saved over itself it is still there)
        std::fs::create_dir_all(&d.temp).unwrap();
        let f = d.outputs.join("x_00000.mid");
        std::fs::write(&f, b"MThd").unwrap();
        save(&[("prefix", json!("x")), ("exists", json!("覆盖"))], Data::Files(Ty::Midi, vec![(f.clone(), 1)]), None, &d).unwrap();
        assert_eq!(std::fs::read(&f).unwrap(), b"MThd");
        let _ = std::fs::remove_dir_all(d.outputs.parent().unwrap());
    }

    /// Files of every kind as they are, with no ffmpeg; the name of a prefix left empty is the kind's own.
    #[test]
    fn files_are_copied() {
        let d = dirs();
        std::fs::create_dir_all(&d.temp).unwrap();
        let put = |name: &str| {
            std::fs::write(d.temp.join(name), name).unwrap();
            (d.temp.join(name), 0)
        };
        let video = Data::Video(vec![put("a.webm"), put("b.mp4")]);
        let none = ("prefix", json!(""));
        let o = save(&[none.clone()], video.clone(), Some(vec!["said"]), &d).unwrap();
        assert!(matches!(&o.shown[..], [Shown::Video(a), Shown::Video(_)] if *a == d.outputs.join("video/Korat_00001_.webm")));
        for (what, kv) in [(Data::Audio(vec![put("c.WAV")]), vec![]), (Data::Audio(vec![put("d.flac")]), vec![("audio_format", json!("flac"))]), (Data::Files(Ty::Mesh, vec![put("e.fbx")]), vec![]), (Data::Files(Ty::Splat, vec![put("f.spz")]), vec![]), (Data::Files(Ty::File, vec![put("g")]), vec![])] {
            save(&[kv, vec![none.clone()]].concat(), what, None, &d).unwrap();
        }
        save(&[none.clone()], Data::Text(vec!["{\"a\":1}".into(), "x".into()]), None, &d).unwrap();
        save(&[none, ("text_format", json!("json"))], Data::Text(vec!["{\"a\":1}".into()]), None, &d).unwrap();
        assert_eq!(
            files(&d.outputs),
            ["3d/Korat_00001_.fbx", "Korat_00001_.spz", "Korat_00002_.bin", "Korat_00003_.txt", "Korat_00004_.txt", "Korat_00005_.json", "audio/Korat_00001_.wav", "audio/Korat_00002_.flac", "video/Korat_00001_.txt", "video/Korat_00001_.webm", "video/Korat_00002_.mp4", "video/Korat_00002_.txt"]
        );
        assert_eq!(std::fs::read_to_string(d.outputs.join("Korat_00005_.json")).unwrap(), "{\n  \"a\": 1\n}");
        assert!(save(&[], Data::Video(vec![(d.temp.join("gone.mp4"), 0)]), None, &d).err().unwrap().starts_with("找不到"));
        assert!(run_local(Do::SaveAny, &params(&[]), &[None], Default::default(), &d).is_err());
        assert_eq!(sound_args("mp3", "V0", "").join(" "), "-vn -c:a libmp3lame -q:a 0");
        assert_eq!((sound_args("mp3", "320k", "").join(" "), sound_args("opus", "", "96k").join(" ")), ("-vn -c:a libmp3lame -b:a 320k".into(), "-vn -c:a libopus -b:a 96k".into()));
        let _ = std::fs::remove_dir_all(d.outputs.parent().unwrap());
    }

    /// Save shows the options of the kind that is wired, a value of its own for each.
    #[test]
    fn it_offers_what_the_kind_has() {
        let mut app = demo_app();
        let n = app.graph.add(Op::SaveAny, 900.0, 0.0);
        let shown = |app: &mut App, from: Option<Op>, kv: &[(&'static str, &str)]| {
            app.graph.disconnect(n, 0);
            if let Some(op) = from {
                let f = app.graph.add(op, 0.0, 0.0);
                app.graph.connect(f, 0, n, 0).unwrap();
            }
            for (k, v) in kv {
                set_param(app, n, k, json!(v));
            }
            refresh_families(app);
            let node = app.graph.node(n).unwrap();
            let g = geom(node);
            assert_eq!(node.shows_input(1), matches!(from, Some(Op::LoadImage | Op::MaskAdjust | Op::LoadVideo | Op::LoadAudio)), "{from:?}: a text beside it");
            g.widgets.iter().map(|(i, _)| def(Op::SaveAny).widgets[*i].key()).collect::<Vec<_>>()
        };
        assert_eq!(shown(&mut app, None, &[]), ["prefix"]);
        assert_eq!(shown(&mut app, Some(Op::LoadImage), &[]), ["prefix", "image_format", "exists"]);
        assert_eq!(shown(&mut app, Some(Op::MaskAdjust), &[("image_format", "jpg")]), ["prefix", "image_format", "jpg_quality", "exists"]);
        assert_eq!(shown(&mut app, Some(Op::LoadImage), &[("image_format", "webp 动图")]), ["prefix", "image_format", "webp_quality", "fps", "exists"]);
        assert_eq!(shown(&mut app, Some(Op::LoadVideo), &[]), ["prefix", "video_format", "exists"]);
        assert_eq!(shown(&mut app, Some(Op::LoadVideo), &[("video_format", "mp4")]), ["prefix", "video_format", "mp4_codec", "exists"]);
        assert_eq!(shown(&mut app, Some(Op::LoadVideo), &[("mp4_codec", "h264")]), ["prefix", "video_format", "mp4_codec", "crf", "exists"]);
        assert_eq!(shown(&mut app, Some(Op::LoadVideo), &[("video_format", "mov"), ("mov_codec", "prores")]), ["prefix", "video_format", "mov_codec", "exists"], "ProRes goes by no CRF");
        assert_eq!(shown(&mut app, Some(Op::LoadAudio), &[("audio_format", "opus")]), ["prefix", "audio_format", "opus_quality", "exists"]);
        assert_eq!(shown(&mut app, Some(Op::TextBox), &[]), ["prefix", "text_format", "exists"]);
        assert_eq!(shown(&mut app, op_of("seed"), &[]), ["prefix", "text_format", "exists"]);
        assert_eq!(shown(&mut app, Some(Op::LoadMesh), &[]), ["prefix", "exists"], "a mesh alone is a file as it is: a model has a node of its own");
        assert_eq!(shown(&mut app, Some(Op::LoadFile), &[]), ["prefix", "exists"]);
        assert_eq!(app.graph.node(n).unwrap().text("image_format"), "webp 动图", "a kind keeps its own");
        // (a model is no file: its wire does not go in, and what is wired says what the slot is)
        let model = app.graph.add(Op::LoadModel, 0.0, 0.0);
        app.graph.disconnect(n, 0);
        assert_eq!(app.graph.connect(model, 0, n, 0).unwrap_err(), "「输入」不接模型");
        assert_eq!(app.graph.shown_in((n, 0)), Ty::Any);
        let seed = app.graph.add(Op::Seed, 0.0, 0.0);
        app.graph.connect(seed, 0, n, 0).unwrap();
        assert_eq!((app.graph.shown_in((n, 0)), port(Do::SaveAny, "caption")), (Ty::Text, Some(1)));
        // (a choice of one kind's only is on the node's row for it)
        for w in &def(Do::SaveAny).widgets {
            if let W::Combo { src: Src::Fixed(of), def, .. } = w {
                assert!(of.contains(def), "{}", w.key());
            }
        }
    }

    #[test]
    fn folders_load_with_their_texts_and_repeats() {
        let d = dirs();
        let set = d.inputs.join("set");
        std::fs::create_dir_all(set.join("3_more")).unwrap();
        let img = |c: [u8; 4]| RgbaImage::from_pixel(4, 3, image::Rgba(c));
        img([255, 0, 0, 255]).save(set.join("a.png")).unwrap();
        img([0, 0, 255, 90]).save(set.join("b.PNG")).unwrap();
        img([0, 255, 0, 255]).save(set.join("3_more/x.png")).unwrap();
        std::fs::write(set.join("b.txt"), " blue\n").unwrap();
        std::fs::write(set.join(".hidden.png"), "x").unwrap();
        let load = |f: &str| run_local(Do::LoadFolder, &[("folder".to_owned(), json!(f))].into_iter().collect(), &[], Default::default(), &d);
        let o = load("set").unwrap();
        let (Some(Data::Image(v)), Some(Data::Text(t))) = (&o.outs[0], &o.outs[1]) else { panic!() };
        assert_eq!(v.iter().map(|p| p.to_rgba().get_pixel(0, 0).0).collect::<Vec<_>>(), [[0, 255, 0, 255], [0, 255, 0, 255], [0, 255, 0, 255], [255, 0, 0, 255], [0, 0, 255, 90]]);
        assert_eq!(t, &["", "", "", "", "blue"]);
        assert!(load("../x").is_err() && load("").is_err() && load("none").is_err());
        let _ = std::fs::remove_dir_all(d.outputs.parent().unwrap());
    }
}
