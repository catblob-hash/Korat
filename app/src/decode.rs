//! Pictures of every kind there is a reader for: the usual ones here, Photoshop's here, those of light (`light`), the rest (AVIF, HEIC,
//! JPEG XL …) by the system's own or ffmpeg; and what a file of another kind looks like to the system (macOS's Quick Look).

use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use image::{DynamicImage, ImageFormat, RgbaImage};

use crate::light::{self, Img};

/// A picture's pixels, as they are shown.
pub fn decode(b: &[u8]) -> Result<RgbaImage, String> {
    match open(b) {
        Ok(img) => Ok(img.look()),
        // (one of light that is packed in a way not read here: as the system shows it)
        Err(e) if light::is(b) => by_file(b, crate::formats::sniff(b).unwrap_or("exr")).ok_or(e),
        Err(e) => Err(e),
    }
}

/// A picture as it is: one of light is not brought to 8 bits.
pub fn open(b: &[u8]) -> Result<Img, String> {
    if let Some(l) = light::read(b) {
        return l.map(Img::Light);
    }
    if b.starts_with(b"8BPS") {
        return psd(b).or_else(|| by_file(b, "psd")).map(Img::Byte).ok_or_else(|| "PSD 读不了".into());
    }
    if crate::pdf::is(b) {
        return crate::pdf::first(b).map(Img::Byte);
    }
    let first = match image::guess_format(b) {
        Ok(ImageFormat::Avif | ImageFormat::OpenExr) | Err(_) => None,
        Ok(f) => Some(image::load_from_memory_with_format(b, f)),
    };
    match first {
        Some(Ok(img)) => Ok(light::of_dynamic(img)),
        first => by_file(b, crate::formats::sniff(b).unwrap_or("bin")).map(Img::Byte).ok_or_else(|| match first {
            Some(Err(e)) => format!("不是能读的图片：{e}"),
            _ => "这种图片在这里读不了：装上 ffmpeg 再试".into(),
        }),
    }
}

/// The same of a file (a TGA says what it is only by its name).
pub fn load(path: &Path) -> Result<RgbaImage, String> {
    let b = std::fs::read(path).map_err(|e| format!("读不了 {}：{e}", path.display()))?;
    if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("tga")) {
        return image::load_from_memory_with_format(&b, ImageFormat::Tga).map(DynamicImage::into_rgba8).map_err(|e| format!("不是能读的图片：{e}"));
    }
    decode(&b)
}

/// Photoshop's picture of all its layers together: 8 or 16 bits, grey, RGB or CMYK.
fn psd(b: &[u8]) -> Option<RgbaImage> {
    let n16 = |at: usize| b.get(at..at + 2).map(|v| u16::from_be_bytes([v[0], v[1]]) as usize);
    let n32 = |at: usize| b.get(at..at + 4).map(|v| u32::from_be_bytes([v[0], v[1], v[2], v[3]]) as usize);
    let (version, channels, h, w, depth, mode) = (n16(4)?, n16(12)?, n32(14)?, n32(18)?, n16(22)?, n16(24)?);
    let colors = match mode {
        1 => 1,
        3 => 3,
        4 => 4,
        _ => return None,
    };
    if version > 2 || channels < colors || channels > 56 || w == 0 || h == 0 || w > 30_000 || h > 30_000 || !(depth == 8 || depth == 16) || w * h > 200_000_000 {
        return None;
    }
    // (its colours, its resources, its layers: each with how long it is first)
    let mut at = 26;
    for k in 0..3 {
        let long = version == 2 && k == 2;
        let size = if long { usize::try_from(u64::from_be_bytes(b.get(at..at + 8)?.try_into().ok()?)).ok()? } else { n32(at)? };
        at = at.checked_add(size)?.checked_add(if long { 8 } else { 4 })?;
    }
    let (way, row) = (n16(at)?, w * depth / 8);
    at += 2;
    let used = channels.min(colors + 1);
    let mut planes: Vec<Vec<u8>> = Vec::new();
    match way {
        0 => {
            for _ in 0..used {
                planes.push(b.get(at..at + row * h)?.to_vec());
                at += row * h;
            }
        }
        1 => {
            // (how long each row is packed, of all channels, then they)
            let wide = if version == 2 { 4 } else { 2 };
            let sizes: Vec<usize> = (0..channels * h).map(|i| if wide == 4 { n32(at + i * 4) } else { n16(at + i * 2) }).collect::<Option<_>>()?;
            at += channels * h * wide;
            for c in 0..used {
                let mut plane = Vec::new();
                for y in 0..h {
                    let size = sizes[c * h + y];
                    let packed = b.get(at..at.checked_add(size)?)?;
                    at += size;
                    let end = plane.len() + row;
                    let mut i = 0;
                    while plane.len() < end && i < packed.len() {
                        let n = packed[i] as i8;
                        i += 1;
                        if n >= 0 {
                            plane.extend(packed.get(i..i + n as usize + 1)?);
                            i += n as usize + 1;
                        } else if n != -128 {
                            plane.extend(std::iter::repeat_n(*packed.get(i)?, (1 - isize::from(n)) as usize));
                            i += 1;
                        }
                    }
                    plane.resize(end, 0);
                }
                planes.push(plane);
            }
        }
        _ => return None,
    }
    let step = depth / 8;
    let v = |c: usize, i: usize| planes[c][i * step];
    Some(RgbaImage::from_fn(w as u32, h as u32, |x, y| {
        let i = y as usize * w + x as usize;
        let a = if planes.len() > colors { v(colors, i) } else { 255 };
        image::Rgba(match colors {
            1 => [v(0, i), v(0, i), v(0, i), a],
            3 => [v(0, i), v(1, i), v(2, i), a],
            _ => {
                let k = u16::from(v(3, i));
                let of = |c: usize| (u16::from(v(c, i)) * k / 255) as u8;
                [of(0), of(1), of(2), a]
            }
        })
    }))
}

/// A picture from other programs' readers, given its bytes.
fn by_file(b: &[u8], ext: &str) -> Option<RgbaImage> {
    #[cfg(feature = "phone")]
    if !ext.is_empty() {
        return crate::phone::picture(b, crate::pics::FULL * 2);
    }
    #[cfg(target_family = "wasm")]
    if !ext.is_empty() {
        return crate::web::decoded(b);
    }
    let dir = Dir::new()?;
    let path = dir.0.join(format!("in.{ext}"));
    std::fs::write(&path, b).ok()?;
    #[cfg(target_os = "macos")]
    {
        let to = dir.0.join("out.png");
        if done(crate::proc::command("/usr/bin/sips").args(["-s", "format", "png"]).arg(&path).arg("--out").arg(&to))
            && let Some(img) = png(&to)
        {
            return Some(img);
        }
    }
    frame(&path)
}

/// A video's first picture (or a picture ffmpeg reads).
pub fn frame(path: &Path) -> Option<RgbaImage> {
    #[cfg(feature = "phone")]
    if path.exists() {
        return crate::phone::poster(path, 1024);
    }
    let dir = Dir::new()?;
    let to = dir.0.join("out.png");
    done(crate::proc::command(crate::graph::ffmpeg()?).args(["-v", "error", "-nostdin", "-y"]).arg("-i").arg(path).args(["-frames:v", "1"]).arg(&to)).then(|| png(&to))?
}

/// What the system's own preview of a file is: its first page, its poster, what stands in it.
pub fn glance(path: &Path, side: u32) -> Option<RgbaImage> {
    // (of these the first page of a PDF alone)
    #[cfg(feature = "phone")]
    if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("pdf")) {
        let page = crate::pdf::first(&std::fs::read(path).ok()?).ok()?;
        let k = f64::from(side) / f64::from(page.width().max(page.height()));
        return Some(if k < 1.0 { image::imageops::thumbnail(&page, (f64::from(page.width()) * k) as u32, (f64::from(page.height()) * k) as u32) } else { page });
    }
    // (an empty file keeps it waiting for good)
    if !cfg!(target_os = "macos") || std::fs::metadata(path).is_ok_and(|m| m.len() == 0) {
        return None;
    }
    let dir = Dir::new()?;
    if !done(crate::proc::command("/usr/bin/qlmanage").args(["-t", "-s", &side.to_string(), "-o"]).arg(&dir.0).arg(path)) {
        return None;
    }
    let made = std::fs::read_dir(&dir.0).ok()?.flatten().map(|e| e.path()).find(|p| p.extension().is_some_and(|e| e == "png"))?;
    png(&made)
}

pub fn png(path: &Path) -> Option<RgbaImage> {
    image::load_from_memory_with_format(&std::fs::read(path).ok()?, ImageFormat::Png).ok().map(DynamicImage::into_rgba8)
}

/// A folder of its own, gone with it.
pub struct Dir(pub std::path::PathBuf);

impl Dir {
    pub fn new() -> Option<Dir> {
        let d = std::env::temp_dir().join(format!("korat-see-{}-{:016x}", std::process::id(), fastrand::u64(..)));
        std::fs::create_dir_all(&d).ok()?;
        Some(Dir(d))
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Runs a program that has half a minute at most.
pub fn done(c: &mut Command) -> bool {
    let Ok(mut child) = c.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn() else { return false };
    let _at_work = AtWork::new(child.id());
    let began = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(s)) => return s.success(),
            Ok(None) if began.elapsed() < Duration::from_secs(30) => std::thread::sleep(Duration::from_millis(15)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return false;
            }
        }
    }
}

/// A program at work for [`done`], stopped if the app closes meanwhile: nobody would wait for it then.
struct AtWork(u32);

static AT_WORK: Mutex<Vec<u32>> = Mutex::new(Vec::new());

impl AtWork {
    fn new(id: u32) -> AtWork {
        #[cfg(unix)]
        {
            static ONCE: std::sync::Once = std::sync::Once::new();
            extern "C" fn stop() {
                for id in AT_WORK.try_lock().map(|v| v.clone()).unwrap_or_default() {
                    unsafe { libc::kill(id as libc::pid_t, libc::SIGKILL) };
                }
            }
            ONCE.call_once(|| {
                unsafe { libc::atexit(stop) };
            });
        }
        AT_WORK.lock().unwrap_or_else(|e| e.into_inner()).push(id);
        AtWork(id)
    }
}

impl Drop for AtWork {
    fn drop(&mut self) {
        AT_WORK.lock().unwrap_or_else(|e| e.into_inner()).retain(|id| *id != self.0);
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// A Photoshop file of 3 × 2, its first row red; packed or not.
    pub fn small_psd(packed: bool) -> Vec<u8> {
        let mut b = b"8BPS\0\x01\0\0\0\0\0\0\0\x03\0\0\0\x02\0\0\0\x03\0\x08\0\x03".to_vec();
        b.extend([0; 12]);
        b.extend(u16::from(packed).to_be_bytes());
        let row = |c: usize, y: usize| if c == 0 && y == 0 { 255u8 } else { 10 };
        if packed {
            (0..6).for_each(|_| b.extend([0, 2]));
        }
        for c in 0..3 {
            for y in 0..2 {
                if packed { b.extend([254, row(c, y)]) } else { b.extend([row(c, y); 3]) }
            }
        }
        b
    }

    #[test]
    fn a_photoshop_file() {
        for packed in [false, true] {
            let b = small_psd(packed);
            let img = decode(&b).unwrap();
            assert_eq!((img.dimensions(), img.get_pixel(2, 0).0, img.get_pixel(0, 1).0), ((3, 2), [255, 10, 10, 255], [10, 10, 10, 255]));
            for cut in 4..b.len() - 1 {
                assert!(psd(&b[..cut]).is_none());
            }
        }
    }

    #[test]
    fn light_without_an_end() {
        let img = image::Rgb32FImage::from_fn(4, 4, |x, _| image::Rgb([x as f32 * 30.0; 3]));
        let s = light::of_dynamic(DynamicImage::ImageRgb32F(img)).look();
        assert!(s.get_pixel(0, 0)[0] == 0 && s.get_pixel(1, 0)[0] > 60 && s.get_pixel(3, 0)[0] > s.get_pixel(1, 0)[0]);
        assert!(decode(b"nothing at all").is_err() && decode(b"").is_err());
        let l = light::tests::sunny(20, 10);
        for b in [l.exr(false).unwrap(), l.hdr().unwrap()] {
            assert!(matches!(open(&b), Ok(Img::Light(l)) if l.img[(10, 2)][0] > 4000.0));
            assert_eq!(decode(&b).unwrap().dimensions(), (20, 10));
        }
    }
}
