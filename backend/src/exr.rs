//! Scene light that comes in: linear OpenEXR pictures, one or a folder of frames packed into a ZIP (what [`crate::hdr::exr`] makes), as the ACEScct frames of 16 bits an HDR job of
//! LTX works on. After ltx-pipelines utils/media_io/exr.py (`load_exr_as_hdr_conditioning`) and color_config.py; what they are told about the file's colours (`--hdr`) stands in most
//! files: the primaries as `chromaticities`, codes instead of light as `colorSpace` ACEScct. A file that says nothing is Rec. 709, as OpenEXR has it.
//!
//! ffmpeg unpacks the pixels, in the file's own numbers: its scaler would cut all light over 1.

use crate::graph::{Ctx, Item};
use crate::hdr;
use crate::jobs::{decode_b64, media_tool};
use crate::media::first_line;
use anyhow::{anyhow, bail, Context, Result};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;

const MAGIC: [u8; 4] = [0x76, 0x2f, 0x31, 0x01];
/// Of a picture (8192 x 8192, as media.rs has it), of a file, of a sequence.
const PIXELS: u64 = 1 << 26;
const FILE: u64 = 2 << 30;
const FRAMES: usize = 4096;

/// A picture or frames, unpacked; the files go with it.
pub struct Scene {
    dir: PathBuf,
    pub n: u32,
    pub w: u32,
    pub h: u32,
    to_acescg: [[f32; 3]; 3],
    log: bool,
}

impl Drop for Scene {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// Whether a file begins as an EXR picture or as a ZIP with one among its first files.
fn begins(b: &[u8]) -> bool {
    // (a file manager packs the folder first, then what is in it)
    b.starts_with(&MAGIC) || b.starts_with(b"PK\x03\x04") && b.windows(4).any(|w| w.eq_ignore_ascii_case(b".exr"))
}

fn is_exr(name: &str) -> bool {
    let f = name.rsplit('/').next().unwrap_or(name);
    !name.starts_with("__MACOSX") && !f.starts_with('.') && f.to_lowercase().ends_with(".exr")
}

/// Whether an item of the graph is scene light, from its first bytes.
pub fn is_scene(it: &Item) -> bool {
    match it {
        Item::Media(s) => {
            let at = s.find(";base64,").map_or(0, |i| i + 8);
            let end = s.len().min(at + 1400) / 4 * 4;
            let part = s.get(at..at + end.saturating_sub(at) / 4 * 4).unwrap_or("");
            decode_b64(part).is_ok_and(|b| begins(&b))
        }
        Item::File(o) => begins(&o.bytes[..o.bytes.len().min(1024)]),
        _ => false,
    }
}

/// The frames of such an item.
pub async fn open(ctx: &Ctx<'_>, it: &Item, dir: PathBuf) -> Result<Scene> {
    let src = crate::raw::save(it, "the EXR file", ctx.file("given")).await?;
    let (s, d) = (src.clone(), dir.clone());
    let r = tokio::task::spawn_blocking(move || unpack(&s, &d)).await?;
    let _ = tokio::fs::remove_file(&src).await;
    if r.is_err() {
        let _ = tokio::fs::remove_dir_all(&dir).await;
    }
    r
}

fn unpack(src: &Path, dir: &Path) -> Result<Scene> {
    std::fs::create_dir_all(dir)?;
    let b = std::fs::read(src)?;
    let mut n = 1;
    if b.starts_with(&MAGIC) {
        std::fs::write(dir.join("00000.exr"), &b)?;
    } else {
        let mut l: Vec<_> = entries(&b)?.into_iter().filter(|e| is_exr(&e.name)).collect();
        if l.is_empty() {
            bail!("there is no EXR picture in the ZIP");
        }
        if l.len() > FRAMES {
            bail!("{} EXR frames are too many: {FRAMES} at most", l.len());
        }
        l.sort_by(|a, b| by_name(&a.name, &b.name));
        n = l.len() as u32;
        for (i, e) in l.iter().enumerate() {
            let mut f = std::fs::File::create(dir.join(format!("{i:05}.exr")))?;
            e.copy(&b, &mut f).with_context(|| format!("unpacking {}", e.name))?;
        }
    }
    let first = std::fs::read(dir.join("00000.exr"))?;
    let h = Head::of(&first).context("the EXR picture cannot be read")?;
    let (p, log) = h.colours();
    Ok(Scene { dir: dir.to_owned(), n, w: h.w, h: h.h, to_acescg: hdr::to_acescg(&p), log })
}

/// Names with their numbers as numbers: frame_2 before frame_10.
fn by_name(a: &str, b: &str) -> std::cmp::Ordering {
    let cut = |s: &str| -> Vec<(String, u128, String)> {
        let mut out = Vec::new();
        let mut c = s.chars().peekable();
        while c.peek().is_some() {
            let mut t = String::new();
            while let Some(x) = c.next_if(|x| !x.is_ascii_digit()) {
                t.push(x);
            }
            let mut d = String::new();
            while let Some(x) = c.next_if(|x| x.is_ascii_digit() && d.len() < 38) {
                d.push(x);
            }
            out.push((t, d.parse().unwrap_or(0), d));
        }
        out
    };
    cut(a).cmp(&cut(b))
}

// ------------------------------------------------------------------ ZIP

struct Entry {
    name: String,
    packed: bool,
    at: usize,
    len: usize,
    size: u64,
}

fn u16_at(b: &[u8], i: usize) -> Result<usize> {
    Ok(u16::from_le_bytes(b.get(i..i + 2).context("the ZIP ends in the middle")?.try_into()?) as usize)
}

fn u32_at(b: &[u8], i: usize) -> Result<usize> {
    Ok(u32::from_le_bytes(b.get(i..i + 4).context("the ZIP ends in the middle")?.try_into()?) as usize)
}

/// The files of a ZIP, from its directory at the end.
fn entries(b: &[u8]) -> Result<Vec<Entry>> {
    let end = (b.len().saturating_sub(65_557)..=b.len().saturating_sub(22)).rev().find(|&i| b[i..].starts_with(b"PK\x05\x06")).context("the ZIP has no directory: it is not whole")?;
    let (n, mut i) = (u16_at(b, end + 10)?, u32_at(b, end + 16)?);
    if n == 0xffff || i == 0xffff_ffff {
        bail!("a ZIP of over 4 GB is not taken: pack fewer frames");
    }
    let mut out = Vec::new();
    for _ in 0..n {
        if b.get(i..i + 4) != Some(b"PK\x01\x02") {
            bail!("the ZIP's directory is damaged");
        }
        let (method, len, size, at) = (u16_at(b, i + 10)?, u32_at(b, i + 20)?, u32_at(b, i + 24)?, u32_at(b, i + 42)?);
        let (name, more) = (u16_at(b, i + 28)?, u16_at(b, i + 30)? + u16_at(b, i + 32)?);
        let name_ = String::from_utf8_lossy(b.get(i + 46..i + 46 + name).context("the ZIP ends in the middle")?).into_owned();
        if is_exr(&name_) {
            if method != 0 && method != 8 || u16_at(b, i + 8)? & 1 != 0 {
                bail!("{name_} is packed in a way that is not taken: an ordinary ZIP, without a password");
            }
            // (its own head may be longer than the directory says)
            let data = at + 30 + u16_at(b, at + 26)? + u16_at(b, at + 28)?;
            if data + len > b.len() {
                bail!("the ZIP ends in the middle");
            }
            out.push(Entry { name: name_, packed: method == 8, at: data, len, size: size as u64 });
        }
        i += 46 + name + more;
    }
    Ok(out)
}

impl Entry {
    fn copy(&self, b: &[u8], to: &mut impl Write) -> Result<()> {
        let d = &b[self.at..self.at + self.len];
        if self.size > FILE {
            bail!("over {} GB", FILE >> 30);
        }
        let n = if self.packed { std::io::copy(&mut flate2::read::DeflateDecoder::new(d).take(self.size + 1), to)? } else { std::io::copy(&mut &*d, to)? };
        if n != self.size {
            bail!("it is damaged");
        }
        Ok(())
    }
}

// ------------------------------------------------------------------ EXR

/// What an EXR file says of itself: the size of the whole picture, its colours.
#[derive(Debug, Default, PartialEq)]
struct Head {
    w: u32,
    h: u32,
    chroma: Option<[f32; 8]>,
    space: String,
    aces: bool,
}

impl Head {
    fn of(b: &[u8]) -> Result<Head> {
        if !b.starts_with(&MAGIC) {
            bail!("it is no OpenEXR file");
        }
        let mut o = Head::default();
        let mut i = 8;
        let word = |i: &mut usize| -> Result<String> {
            let n = b.get(*i..).and_then(|r| r.iter().take(256).position(|c| *c == 0)).context("its head is damaged")?;
            let s = String::from_utf8_lossy(&b[*i..*i + n]).into_owned();
            *i += n + 1;
            Ok(s)
        };
        loop {
            let name = word(&mut i)?;
            if name.is_empty() {
                break;
            }
            word(&mut i)?;
            let n = b.get(i..i + 4).map(|v| u32::from_le_bytes([v[0], v[1], v[2], v[3]]) as usize).context("its head is damaged")?;
            let v = b.get(i + 4..i + 4 + n).context("its head is damaged")?;
            let f = |k: usize| v.get(4 * k..4 * k + 4).map(|v| [v[0], v[1], v[2], v[3]]);
            match name.as_str() {
                "displayWindow" if n == 16 => {
                    let c: [i64; 4] = std::array::from_fn(|k| i64::from(i32::from_le_bytes(f(k).unwrap_or_default())));
                    (o.w, o.h) = (u32::try_from(c[2] - c[0] + 1).unwrap_or(0), u32::try_from(c[3] - c[1] + 1).unwrap_or(0));
                }
                "chromaticities" if n == 32 => o.chroma = Some(std::array::from_fn(|k| f32::from_le_bytes(f(k).unwrap_or_default()))),
                "colorSpace" | "oiio:ColorSpace" if o.space.is_empty() => o.space = String::from_utf8_lossy(v).trim_matches('\0').to_lowercase(),
                "acesImageContainerFlag" if n == 4 => o.aces = v[0] == 1,
                _ => {}
            }
            i += 4 + n;
        }
        if o.w == 0 || o.h == 0 || u64::from(o.w) * u64::from(o.h) > PIXELS {
            bail!("a picture of {} x {}", o.w, o.h);
        }
        Ok(o)
    }

    /// Its primaries and white, and whether its numbers are ACEScct codes.
    fn colours(&self) -> (hdr::Primaries, bool) {
        let s = &self.space;
        let named = |w: &[&str]| w.iter().any(|w| s.contains(w));
        if named(&["acescct"]) {
            return (hdr::ACESCG, true);
        }
        let sane = |c: &[f32; 8]| c.iter().all(|v| v.is_finite() && (-1.0..=1.5).contains(v)) && [1, 3, 5, 7].iter().all(|i| c[*i].abs() > 1e-6);
        let p = match self.chroma {
            Some(c) if sane(&c) => std::array::from_fn(|i| [f64::from(c[2 * i]), f64::from(c[2 * i + 1])]),
            _ if self.aces || named(&["2065", "ap0"]) => hdr::ACES,
            _ if named(&["acescg", "ap1"]) => hdr::ACESCG,
            _ if named(&["2020"]) => hdr::REC2020,
            _ => hdr::REC709,
        };
        (p, false)
    }
}

fn half(h: u16) -> f32 {
    let (s, e, m) = (if h >> 15 == 1 { -1.0 } else { 1.0 }, i32::from(h >> 10 & 31), f32::from(h & 1023));
    s * match e {
        0 => m * 2f32.powi(-24),
        31 => if m == 0.0 { f32::INFINITY } else { f32::NAN },
        _ => (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    }
}

/// Bilinear, the picture laid over w x h and its middle taken (resize_and_center_crop; `torch.nn.functional.interpolate`, corners not kept): for the places of one side of the
/// result the two it is made of and the second's share.
fn places(from: u32, new: u32, to: u32) -> Vec<(usize, usize, f32)> {
    let cut = (new - to) / 2;
    (0..to)
        .map(|i| {
            let at = ((f64::from(i + cut) + 0.5) * f64::from(from) / f64::from(new) - 0.5).max(0.0) as f32;
            let a = (at.floor() as usize).min(from as usize - 1);
            (a, (a + 1).min(from as usize - 1), at - a as f32)
        })
        .collect()
}

impl Scene {
    /// Its frames by their numbers (which do not go down; behind the end: the last one) at w x h as ACEScct, raw RGB of 16 bits.
    pub fn frames(&self, picks: &[u64], (w, h): (u32, u32), to: &Path) -> Result<()> {
        let names = self.dir.join("%05d.exr");
        let said = |o: &std::process::Output| first_line(String::from_utf8_lossy(&o.stderr).trim()).to_owned();
        let quiet = |c: &mut std::process::Command| {
            #[cfg(windows)]
            std::os::windows::process::CommandExt::creation_flags(c, crate::win::CREATE_NO_WINDOW);
            c.stdin(Stdio::null());
        };
        let mut p = media_tool("ffprobe").into_std();
        quiet(&mut p);
        let o = p.args(["-v", "error", "-show_entries", "stream=pix_fmt,width,height", "-of", "json"]).arg(self.dir.join("00000.exr")).output().map_err(|e| anyhow!("ffprobe: {e}"))?;
        let v: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap_or_default();
        let s = &v["streams"][0];
        let pix = s["pix_fmt"].as_str().unwrap_or_default().to_owned();
        let deep = pix.ends_with("f32le");
        let planes = if pix.starts_with("gbrap") { 4 } else if pix.starts_with("gbrp") { 3 } else { 1 };
        if !(deep || pix.ends_with("f16le")) || pix.starts_with("ya") || (s["width"].as_u64(), s["height"].as_u64()) != (Some(u64::from(self.w)), Some(u64::from(self.h))) {
            bail!("the EXR picture cannot be read: {}", if pix.is_empty() { said(&o) } else { format!("its pixels are {pix}") });
        }
        let mut c = media_tool("ffmpeg").into_std();
        quiet(&mut c);
        c.args(["-v", "error", "-nostdin", "-f", "image2", "-start_number", "0", "-i"]).arg(&names).args(["-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", &pix, "pipe:1"]);
        let mut child = c.stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().map_err(|e| anyhow!("ffmpeg: {e}"))?;
        let mut out = std::io::BufReader::with_capacity(4 << 20, child.stdout.take().context("ffmpeg")?);
        let px = self.w as usize * self.h as usize;
        let mut raw = vec![0u8; px * planes * if deep { 4 } else { 2 }];
        let scale = f64::max(f64::from(h) / f64::from(self.h), f64::from(w) / f64::from(self.w));
        let new = |n: u32, least: u32| ((f64::from(n) * scale).ceil() as u32).max(least);
        let (xs, ys) = (places(self.w, new(self.w, w), w), places(self.h, new(self.h, h), h));
        let mut f = std::io::BufWriter::with_capacity(4 << 20, std::fs::File::create(to)?);
        let (mut there, mut made) = (0u64, Vec::<u8>::new());
        let last = u64::from(self.n) - 1;
        let mut ok = Ok(());
        for k in picks.iter().map(|k| (*k).min(last)) {
            while there <= k {
                if let Err(e) = out.read_exact(&mut raw) {
                    ok = Err(e);
                    break;
                }
                there += 1;
                made.clear();
            }
            if ok.is_err() {
                break;
            }
            if made.is_empty() {
                made = self.frame(&raw, deep, planes, &xs, &ys);
            }
            f.write_all(&made)?;
        }
        drop(out); // (it may have more of them)
        let o = child.wait_with_output()?;
        if ok.is_err() {
            bail!("the EXR frames cannot be read: {}", if o.stderr.is_empty() { "one is of another size, or damaged".into() } else { said(&o) });
        }
        Ok(f.flush()?)
    }

    fn frame(&self, raw: &[u8], deep: bool, planes: usize, xs: &[(usize, usize, f32)], ys: &[(usize, usize, f32)]) -> Vec<u8> {
        let (w, px) = (self.w as usize, self.w as usize * self.h as usize);
        // (planes G B R, or one grey)
        let plane = if planes == 1 { [0, 0, 0] } else { [2, 0, 1] };
        let at = |c: usize, y: usize, x: usize| -> f32 {
            let i = plane[c] * px + y * w + x;
            let v = if deep { f32::from_le_bytes([raw[4 * i], raw[4 * i + 1], raw[4 * i + 2], raw[4 * i + 3]]) } else { half(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]])) };
            if v.is_finite() { v } else if v == f32::INFINITY { 65504.0 } else { 0.0 }
        };
        let mut o = vec![0u8; xs.len() * ys.len() * 6];
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(8);
        let rows = ys.len().div_ceil(threads).max(1);
        std::thread::scope(|s| {
            for (part, ys) in o.chunks_mut(rows * xs.len() * 6).zip(ys.chunks(rows)) {
                let at = &at;
                s.spawn(move || {
                    for (row, &(y0, y1, fy)) in part.chunks_exact_mut(xs.len() * 6).zip(ys) {
                        for (p, &(x0, x1, fx)) in row.chunks_exact_mut(6).zip(xs) {
                            let v: [f32; 3] = std::array::from_fn(|c| (at(c, y0, x0) * (1.0 - fx) + at(c, y0, x1) * fx) * (1.0 - fy) + (at(c, y1, x0) * (1.0 - fx) + at(c, y1, x1) * fx) * fy);
                            let v = if self.log { v.map(|v| v.clamp(0.0, 1.0)) } else { hdr::on(&self.to_acescg, v).map(hdr::compress) };
                            for (c, v) in v.into_iter().enumerate() {
                                p[2 * c..2 * c + 2].copy_from_slice(&((v * 65535.0).round() as u16).to_le_bytes());
                            }
                        }
                    }
                });
            }
        });
        o
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn head(attrs: &[(&str, &str, Vec<u8>)]) -> Vec<u8> {
        let mut b = [MAGIC.to_vec(), vec![2, 0, 0, 0]].concat();
        for (n, t, v) in attrs {
            b.extend([n.as_bytes(), b"\0", t.as_bytes(), b"\0", &(v.len() as u32).to_le_bytes(), v].concat());
        }
        b.push(0);
        b
    }

    #[test]
    fn what_a_file_says() {
        let win = ("displayWindow", "box2i", [0i32, 0, 1919, 1079].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
        let of = |more: Vec<(&str, &str, Vec<u8>)>| Head::of(&head(&[vec![win.clone()], more].concat())).unwrap();
        let plain = of(vec![]);
        assert_eq!((plain.w, plain.h, plain.colours()), (1920, 1080, (hdr::REC709, false)));
        assert_eq!(of(vec![("colorSpace", "string", b"ACEScct".to_vec())]).colours(), (hdr::ACESCG, true));
        assert_eq!(of(vec![("colorSpace", "string", b"ACEScg".to_vec())]).colours(), (hdr::ACESCG, false));
        assert_eq!(of(vec![("acesImageContainerFlag", "int", vec![1, 0, 0, 0])]).colours().0, hdr::ACES);
        // the file's own primaries come before a name
        let c = [0.708f32, 0.292, 0.17, 0.797, 0.131, 0.046, 0.3127, 0.329];
        let p = of(vec![("chromaticities", "chromaticities", c.iter().flat_map(|v| v.to_le_bytes()).collect()), ("colorSpace", "string", b"sRGB".to_vec())]).colours().0;
        assert!(p.iter().flatten().zip(hdr::REC2020.iter().flatten()).all(|(a, b)| (a - b).abs() < 1e-6));
        assert!(Head::of(b"PK\x03\x04").is_err() && Head::of(&head(&[])).is_err() && Head::of(&head(&[win])[..20]).is_err());
        for (h, v) in [(0x3c00u16, 1.0f32), (0xc000, -2.0), (0x7bff, 65504.0), (0x0001, 2f32.powi(-24)), (0x3555, 0.333_251_95), (0, 0.0)] {
            assert_eq!(half(h), v);
        }
    }

    #[test]
    fn packed_frames() {
        use std::cmp::Ordering::Less;
        assert!(by_name("a/frame_2.exr", "a/frame_10.exr") == Less && by_name("f_09.exr", "f_10.exr") == Less && by_name("a1.exr", "b0.exr") == Less);
        // a stored file and a packed one, in the wrong order, beside what file managers leave
        let mut z: Vec<u8> = Vec::new();
        let mut dir: Vec<u8> = Vec::new();
        let mut k = 0u16;
        for (name, data, packed) in [("s/", &b""[..], false), ("s/f_10.exr", b"tenth", true), ("__MACOSX/s/._f_10.exr", b"x", false), ("s/f_9.exr", b"ninth", false)] {
            let d = if packed {
                let mut e = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
                e.write_all(data).unwrap();
                e.finish().unwrap()
            } else {
                data.to_vec()
            };
            let at = z.len() as u32;
            let mid: Vec<u8> = [&20u16.to_le_bytes()[..], &[0, 0], &(if packed { 8u16 } else { 0 }).to_le_bytes(), &[0; 8], &(d.len() as u32).to_le_bytes(), &(data.len() as u32).to_le_bytes(), &(name.len() as u16).to_le_bytes(), &[0, 0]].concat();
            z.extend([b"PK\x03\x04", &mid[..], name.as_bytes(), &d].concat());
            dir.extend([b"PK\x01\x02\x14\x00", &mid[..], &[0; 10], &at.to_le_bytes(), name.as_bytes()].concat());
            k += 1;
        }
        let at = z.len() as u32;
        z.extend(&dir);
        z.extend([b"PK\x05\x06\0\0\0\0", &k.to_le_bytes()[..], &k.to_le_bytes(), &(dir.len() as u32).to_le_bytes(), &at.to_le_bytes(), &[0, 0]].concat());
        assert!(begins(&z) && !begins(b"PK\x03\x04no pictures here at all, only a letter or two") && begins(&MAGIC));
        let e = entries(&z).unwrap();
        assert_eq!(e.iter().map(|e| e.name.as_str()).collect::<Vec<_>>(), ["s/f_10.exr", "s/f_9.exr"]);
        let mut o = Vec::new();
        e[0].copy(&z, &mut o).unwrap();
        assert_eq!(o, b"tenth");
        assert!(entries(&z[..z.len() - 30]).is_err());
    }

    /// Frames out as EXR and in again: the codes they were, but for half floats' steps (skipped without ffmpeg).
    #[test]
    fn out_and_in_again() {
        if !std::process::Command::new("ffmpeg").arg("-version").output().is_ok_and(|o| o.status.success()) {
            return;
        }
        let d = std::env::temp_dir().join(format!("korat-exr-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        // 3 frames of greys and pale colours, from black to 50 times diffuse white
        let (w, h, n) = (48usize, 32usize, 3usize);
        let code = |t: usize, y: usize, x: usize, c: usize| ((0.075 + 0.8 * (x + 7 * t) as f64 / 64.0 + if y > 16 && x > 8 { 0.004 * c as f64 } else { 0.0 }) * 65535.0).round() as u16;
        let raw: Vec<u8> = (0..n * h * w * 3).flat_map(|i| code(i / (h * w * 3), i / (w * 3) % h, i / 3 % w, i % 3).to_le_bytes()).collect();
        std::fs::write(d.join("raw"), &raw).unwrap();
        let zip = hdr::exr(&d.join("raw"), (w as u32, h as u32), n as u32, 24, &d.join("made")).unwrap();
        assert!(begins(&zip));
        std::fs::write(d.join("zip"), &zip).unwrap();
        let s = unpack(&d.join("zip"), &d.join("scene")).unwrap();
        assert_eq!((s.n, s.w, s.h, s.log), (3, w as u32, h as u32, false));
        // (behind the end the last one; a frame twice)
        s.frames(&[0, 1, 1, 2, 9], (w as u32, h as u32), &d.join("back")).unwrap();
        let back = std::fs::read(d.join("back")).unwrap();
        assert_eq!(back.len(), 5 * h * w * 6);
        let of = |b: &[u8], f: usize| -> Vec<i32> { b[f * h * w * 6..(f + 1) * h * w * 6].chunks_exact(2).map(|v| i32::from(u16::from_le_bytes([v[0], v[1]]))).collect() };
        for (k, f) in [0, 1, 1, 2, 2].into_iter().enumerate() {
            let most = of(&raw, f).iter().zip(of(&back, k)).map(|(a, b)| (a - b).abs()).max().unwrap();
            assert!(most <= 12, "frame {k}: {most} of 65535");
        }
        // half the size: means of four in light, not in codes
        s.frames(&[0], (w as u32 / 2, h as u32 / 2), &d.join("small")).unwrap();
        assert_eq!(std::fs::metadata(d.join("small")).unwrap().len() as usize, h / 2 * (w / 2) * 6);
        drop(s);
        assert!(!d.join("scene").exists());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn fitted() {
        // torch.nn.functional.interpolate(.., mode="bilinear", align_corners=False) of 4 values to 6 and to 2
        let v = [0.0f32, 1.0, 2.0, 3.0];
        let to = |n: u32, cut: u32| places(4, n, cut).iter().map(|&(a, b, f)| v[a] * (1.0 - f) + v[b] * f).collect::<Vec<_>>();
        let near = |a: Vec<f32>, b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-6);
        assert!(near(to(6, 6), &[0.0, 0.5, 7.0 / 6.0, 11.0 / 6.0, 2.5, 3.0]) && near(to(2, 2), &[0.5, 2.5]) && near(to(4, 4), &v) && near(to(6, 4), &[0.5, 7.0 / 6.0, 11.0 / 6.0, 2.5]));
    }
}
