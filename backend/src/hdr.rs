//! HDR videos of LTX-2.5 (the makers' IC-LoRA SDR-To-HDR): what its network sees and makes is ACEScct, a logarithm of scene light in ACEScg's primaries. A video goes in as
//! that, in 16 bits, and what comes out becomes a BT.2020 HLG video of 10 bits and, on demand, linear EXR frames.
//!
//! After github.com/Lightricks/LTX-2: ltx-core hdr.py, color/primaries.py, color/hlg.py; ltx-pipelines hdr_ic_lora.py, utils/media_io/exr_writer.py. The curves are the
//! standards' (S-2016-001 ACEScct, IEC 61966-2-1, ITU-R BT.2100), the matrices follow from the primaries' chromaticities with Bradford's adaptation.

use anyhow::{anyhow, bail, Context, Result};
use std::io::{Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::OnceLock;

type M3 = [[f64; 3]; 3];

fn mul(a: &M3, b: &M3) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

fn inv(m: &M3) -> M3 {
    let c = |i: usize, j: usize| {
        let (a, b, x, y) = ((i + 1) % 3, (i + 2) % 3, (j + 1) % 3, (j + 2) % 3);
        m[a][x] * m[b][y] - m[a][y] * m[b][x]
    };
    let det: f64 = (0..3).map(|j| m[0][j] * c(0, j)).sum();
    std::array::from_fn(|i| std::array::from_fn(|j| c(j, i) / det))
}

fn apply(m: &M3, v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| (0..3).map(|k| m[i][k] * v[k]).sum())
}

/// Chromaticities of red, green, blue and white.
pub type Primaries = [[f64; 2]; 4];
pub const REC709: Primaries = [[0.64, 0.33], [0.30, 0.60], [0.15, 0.06], [0.3127, 0.3290]];
pub const REC2020: Primaries = [[0.708, 0.292], [0.170, 0.797], [0.131, 0.046], [0.3127, 0.3290]];
pub const ACESCG: Primaries = [[0.713, 0.293], [0.165, 0.830], [0.128, 0.044], [0.32168, 0.33767]];
pub const ACES: Primaries = [[0.7347, 0.2653], [0.0, 1.0], [0.0001, -0.0770], [0.32168, 0.33767]];

fn xyz(c: [f64; 2]) -> [f64; 3] {
    [c[0] / c[1], 1.0, (1.0 - c[0] - c[1]) / c[1]]
}

/// Linear RGB to XYZ.
fn to_xyz(p: &Primaries) -> M3 {
    let col = [xyz(p[0]), xyz(p[1]), xyz(p[2])];
    let m: M3 = std::array::from_fn(|i| std::array::from_fn(|j| col[j][i]));
    let s = apply(&inv(&m), xyz(p[3]));
    std::array::from_fn(|i| std::array::from_fn(|j| m[i][j] * s[j]))
}

/// Linear RGB of one set of primaries to another's.
fn between(a: &Primaries, b: &Primaries) -> M3 {
    const BRADFORD: M3 = [[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]];
    let (wa, wb) = (apply(&BRADFORD, xyz(a[3])), apply(&BRADFORD, xyz(b[3])));
    let scale: M3 = std::array::from_fn(|i| std::array::from_fn(|j| if i == j { wb[i] / wa[i] } else { 0.0 }));
    let adapt = mul(&inv(&BRADFORD), &mul(&scale, &BRADFORD));
    mul(&inv(&to_xyz(b)), &mul(&adapt, &to_xyz(a)))
}

/// Linear light of these primaries as ACEScg.
pub fn to_acescg(p: &Primaries) -> [[f32; 3]; 3] {
    single(between(p, &ACESCG))
}

fn single(m: M3) -> [[f32; 3]; 3] {
    m.map(|r| r.map(|v| v as f32))
}

pub fn compress(x: f32) -> f32 {
    let x = x.max(0.0);
    (if x > 0.007_812_5 { (x.max(1e-12).log2() + 9.72) / 17.52 } else { 10.540_238 * x + 0.072_905_53 }).clamp(0.0, 1.0)
}

fn expand(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    (if c > 0.155_251_14 { (c * 17.52 - 9.72).exp2() } else { (c - 0.072_905_53) / 10.540_238 }).max(0.0)
}

fn srgb(v: f32) -> f32 {
    if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
}

pub fn on(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|i| m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2])
}

/// Raw RGB8 frames of an ordinary video (sRGB) as ACEScct in 16 bits (`to_acescct_working_space` of `srgb_eotf_to_linear`).
pub fn to_working(from: &Path, to: &Path) -> Result<()> {
    let lin: Vec<f32> = (0..256).map(|i| srgb(i as f32 / 255.0)).collect();
    let m = single(between(&REC709, &ACESCG));
    let mut r = std::io::BufReader::with_capacity(3 << 20, std::fs::File::open(from)?);
    let mut w = std::io::BufWriter::with_capacity(6 << 20, std::fs::File::create(to)?);
    let (mut b, mut o) = (vec![0u8; 3 << 18], Vec::with_capacity(6 << 18));
    loop {
        let n = fill(&mut r, &mut b)?;
        o.clear();
        for p in b[..n].chunks_exact(3) {
            for v in on(&m, [lin[p[0] as usize], lin[p[1] as usize], lin[p[2] as usize]]) {
                o.extend_from_slice(&((compress(v) * 65535.0).round() as u16).to_le_bytes());
            }
        }
        w.write_all(&o)?;
        if n < b.len() {
            break;
        }
    }
    Ok(w.flush()?)
}

fn fill(r: &mut impl Read, b: &mut [u8]) -> Result<usize> {
    let mut n = 0;
    while n < b.len() {
        match r.read(&mut b[n..])? {
            0 => break,
            k => n += k,
        }
    }
    Ok(n)
}

/// ACEScct of 16 bits -> scene light, a table for the curve.
fn expanded() -> &'static [f32] {
    static T: OnceLock<Vec<f32>> = OnceLock::new();
    T.get_or_init(|| (0..65536).map(|i| expand(i as f32 / 65535.0)).collect())
}

/// Scene light in BT.2020 as an HLG signal: diffuse white (1) at 75%, what is brighter rolled off below the top (hlg.py HlgGpuConverter).
fn hlg(v: f32) -> f32 {
    const A: f32 = 0.178_832_77;
    const B: f32 = 0.284_668_92;
    const C: f32 = 0.559_910_7;
    // (the inverse OETF of 0.75)
    let white = (((0.75 - C) / A).exp() + B) / 12.0;
    let roll = white / (1.0 - white);
    let x = if v <= 1.0 { v.max(0.0) * white } else { 1.0 - (1.0 - white) * (-roll * (v - 1.0)).exp() };
    (if x <= 1.0 / 12.0 { (3.0 * x).sqrt() } else { A * (12.0 * x - B).max(1e-12).ln() + C }).clamp(0.0, 1.0)
}

/// What a frame of ACEScct becomes.
#[derive(Clone, Copy, PartialEq)]
pub enum Out {
    /// BT.2020 HLG, RGB of 16 bits
    Hlg,
    /// linear light in Rec. 709's primaries, fp32, planes G B R (ffmpeg's gbrpf32le)
    Linear,
}

fn convert(src: &[u8], out: Out, to: &mut Vec<u8>) {
    let t = expanded();
    static M: OnceLock<[[[f32; 3]; 3]; 2]> = OnceLock::new();
    let m = M.get_or_init(|| [single(between(&ACESCG, &REC709)), single(between(&REC709, &REC2020))]);
    let px = src.len() / 6;
    to.clear();
    to.resize(px * if out == Out::Hlg { 6 } else { 12 }, 0);
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(8);
    let at = |i: usize| -> [f32; 3] {
        let v: [f32; 3] = std::array::from_fn(|c| t[u16::from_le_bytes([src[i * 6 + c * 2], src[i * 6 + c * 2 + 1]]) as usize]);
        on(&m[0], v).map(|x| x.max(0.0))
    };
    if out == Out::Hlg {
        let each = px.div_ceil(threads).max(1);
        std::thread::scope(|s| {
            for (k, part) in to.chunks_mut(each * 6).enumerate() {
                let at = &at;
                s.spawn(move || {
                    for (i, o) in part.chunks_exact_mut(6).enumerate() {
                        for (c, v) in on(&m[1], at(k * each + i)).into_iter().enumerate() {
                            o[c * 2..c * 2 + 2].copy_from_slice(&((hlg(v) * 65535.0).round() as u16).to_le_bytes());
                        }
                    }
                });
            }
        });
        return;
    }
    for i in 0..px {
        let v = at(i);
        for (plane, c) in [(0, 1), (1, 2), (2, 0)] {
            to[(plane * px + i) * 4..(plane * px + i) * 4 + 4].copy_from_slice(&v[c].to_le_bytes());
        }
    }
}

/// Raw ACEScct frames (RGB of 16 bits, w x h) through a conversion into an ffmpeg that has `args` behind its input.
fn through(frames: &Path, (w, h): (u32, u32), n: u32, fps: u64, out: Out, args: &[&std::ffi::OsStr]) -> Result<()> {
    let mut c = Command::new("ffmpeg");
    #[cfg(windows)]
    std::os::windows::process::CommandExt::creation_flags(&mut c, crate::win::CREATE_NO_WINDOW);
    c.args(["-v", "error", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", if out == Out::Hlg { "rgb48le" } else { "gbrpf32le" }, "-s", &format!("{w}x{h}"), "-r", &fps.to_string(), "-i", "pipe:0"]);
    let mut child = c.args(args).stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::piped()).spawn().map_err(|e| anyhow!("ffmpeg: {e}"))?;
    let mut pipe = child.stdin.take().context("ffmpeg")?;
    let mut f = std::fs::File::open(frames)?;
    let (mut b, mut o) = (vec![0u8; w as usize * h as usize * 6], Vec::new());
    let mut fed = Ok(());
    for _ in 0..n {
        f.read_exact(&mut b).context("the decoded frames")?;
        convert(&b, out, &mut o);
        fed = pipe.write_all(&o);
        if fed.is_err() {
            break; // (it has said why)
        }
    }
    drop(pipe);
    let r = child.wait_with_output()?;
    if !r.status.success() || fed.is_err() {
        bail!("ffmpeg failed: {}", String::from_utf8_lossy(&r.stderr).trim());
    }
    Ok(())
}

/// The frames as a video: H.265, 10 bits, BT.2020 HLG, with a sound if there is one (raw fp32 in two channels, its rate).
pub fn video(frames: &Path, size: (u32, u32), n: u32, fps: u64, sound: Option<(&Path, u64)>, to: &Path, about: &str) -> Result<()> {
    let s = |x: &'static str| std::ffi::OsStr::new(x);
    let (rate, note) = (sound.map_or(String::new(), |s| s.1.to_string()), format!("comment={about}"));
    let mut a = Vec::new();
    if let Some((p, _)) = sound {
        a.extend([s("-f"), s("f32le"), s("-ar"), std::ffi::OsStr::new(&rate), s("-ac"), s("2"), s("-i"), p.as_os_str(), s("-c:a"), s("aac"), s("-b:a"), s("256k"), s("-shortest")]);
    }
    a.extend(
        ["-vf", "scale=out_color_matrix=bt2020:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv420p10le", "-c:v", "libx265", "-preset", "medium", "-crf", "14", "-tag:v", "hvc1", "-x265-params",
            "log-level=error:colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc:hdr10-opt=0", "-color_primaries", "bt2020", "-color_trc", "arib-std-b67", "-colorspace", "bt2020nc", "-color_range", "tv", "-video_track_timescale", crate::jobs::TICKS, "-movflags", "+faststart", "-metadata"]
        .map(s),
    );
    a.extend([std::ffi::OsStr::new(&note), to.as_os_str()]);
    through(frames, size, n, fps, Out::Hlg, &a)
}

/// The frames as linear EXR files (half floats), all of them in a ZIP.
pub fn exr(frames: &Path, size: (u32, u32), n: u32, fps: u64, dir: &Path) -> Result<Vec<u8>> {
    std::fs::create_dir_all(dir)?;
    let s = |x: &'static str| std::ffi::OsStr::new(x);
    let to = dir.join("frame_%05d.exr");
    through(frames, size, n, fps, Out::Linear, &[s("-c:v"), s("exr"), s("-compression"), s("zip16"), s("-format"), s("half"), s("-start_number"), s("0"), to.as_os_str()])?;
    let mut names: Vec<_> = std::fs::read_dir(dir)?.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "exr")).collect();
    names.sort();
    let mut z = Zip::default();
    for p in &names {
        z.add(&p.file_name().unwrap_or_default().to_string_lossy(), &std::fs::read(p)?)?;
        let _ = std::fs::remove_file(p);
    }
    Ok(z.done())
}

/// A ZIP of files as they are (EXR has its own compression).
#[derive(Default)]
struct Zip {
    out: Vec<u8>,
    list: Vec<u8>,
    n: u16,
}

impl Zip {
    fn add(&mut self, name: &str, data: &[u8]) -> Result<()> {
        let (at, len) = (u32::try_from(self.out.len()), u32::try_from(data.len()));
        let (Ok(at), Ok(len)) = (at, len) else { bail!("the EXR frames are more than 4 GB: a shorter video, or a smaller one") };
        let mut head = Vec::new();
        head.extend_from_slice(&[20, 0, 0, 0, 0, 0, 0, 0, 0x21, 0x50]); // (version 2.0, stored, 2020-01-01)
        head.extend_from_slice(&crc32(data).to_le_bytes());
        head.extend_from_slice(&len.to_le_bytes());
        head.extend_from_slice(&len.to_le_bytes());
        head.extend_from_slice(&(name.len() as u16).to_le_bytes());
        head.extend_from_slice(&[0, 0]);
        self.out.extend_from_slice(b"PK\x03\x04");
        self.out.extend_from_slice(&head);
        self.out.extend_from_slice(name.as_bytes());
        self.out.extend_from_slice(data);
        self.list.extend_from_slice(b"PK\x01\x02\x14\x00");
        self.list.extend_from_slice(&head);
        self.list.extend_from_slice(&[0; 10]);
        self.list.extend_from_slice(&at.to_le_bytes());
        self.list.extend_from_slice(name.as_bytes());
        self.n += 1;
        Ok(())
    }

    fn done(mut self) -> Vec<u8> {
        let (at, len) = (self.out.len() as u32, self.list.len() as u32);
        self.out.append(&mut self.list);
        self.out.extend_from_slice(b"PK\x05\x06\0\0\0\0");
        self.out.extend_from_slice(&self.n.to_le_bytes());
        self.out.extend_from_slice(&self.n.to_le_bytes());
        self.out.extend_from_slice(&len.to_le_bytes());
        self.out.extend_from_slice(&at.to_le_bytes());
        self.out.extend_from_slice(&[0, 0]);
        self.out
    }
}

fn crc32(b: &[u8]) -> u32 {
    static T: OnceLock<[u32; 256]> = OnceLock::new();
    let t = T.get_or_init(|| std::array::from_fn(|i| (0..8).fold(i as u32, |c, _| if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 })));
    !b.iter().fold(!0u32, |c, v| t[((c ^ u32::from(*v)) & 255) as usize] ^ (c >> 8))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn primaries() {
        // colour-science, matrix_RGB_to_RGB(.., "Bradford"): BT.709 -> BT.2020 and ACEScg -> BT.709 as published (BT.2087; the ACES utilities)
        let near = |m: &M3, w: &M3, e: f64| m.iter().flatten().zip(w.iter().flatten()).all(|(a, b)| (a - b).abs() < e);
        assert!(near(&between(&REC709, &REC2020), &[[0.6274, 0.3293, 0.0433], [0.0691, 0.9195, 0.0114], [0.0164, 0.0880, 0.8956]], 6e-5));
        assert!(near(&between(&ACESCG, &REC709), &[[1.70505, -0.62179, -0.08326], [-0.13026, 1.14080, -0.01055], [-0.02400, -0.12897, 1.15297]], 6e-5));
        let i = mul(&between(&REC709, &ACESCG), &between(&ACESCG, &REC709));
        assert!(near(&i, &[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], 1e-12));
    }

    #[test]
    fn curves() {
        // ACEScct's own reference values (S-2016-001: 0.18 -> 0.4135884, 0 -> 0.0729055) and back again
        assert!((compress(0.18) - 0.413_588_4).abs() < 1e-6 && (compress(0.0) - 0.072_905_53).abs() < 1e-7 && (compress(1.0) - 0.554_794_5).abs() < 1e-6);
        for x in [0.0f32, 0.001, 0.0078, 0.01, 0.5, 4.0, 200.0] {
            assert!((expand(compress(x)) - x).abs() <= x * 1e-4 + 1e-6, "{x}");
        }
        // BT.2100: white of a scene (1) at 75%, black at 0, highlights below the top and rising
        assert!((hlg(1.0) - 0.75).abs() < 1e-5 && hlg(0.0) == 0.0 && hlg(2.0) > 0.75 && hlg(2.0) < hlg(8.0) && hlg(1e6) <= 1.0);
        // an SDR grey stays grey and comes back
        let (a, b) = (single(between(&REC709, &ACESCG)), single(between(&ACESCG, &REC709)));
        let v = on(&b, on(&a, [0.5; 3]).map(|x| expand(compress(x))));
        assert!(v.iter().all(|x| (x - 0.5).abs() < 1e-4), "{v:?}");
    }

    #[test]
    fn files() {
        let d = std::env::temp_dir().join(format!("korat-hdr-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let (a, b) = (d.join("a"), d.join("b"));
        std::fs::write(&a, [0u8, 0, 0, 255, 255, 255, 128, 64, 32]).unwrap();
        to_working(&a, &b).unwrap();
        let w: Vec<u16> = std::fs::read(&b).unwrap().chunks(2).map(|p| u16::from_le_bytes([p[0], p[1]])).collect();
        assert_eq!((w.len(), w[0]), (9, (0.072_905_53f32 * 65535.0).round() as u16));
        assert!(w[3..6].iter().all(|v| (f32::from(*v) / 65535.0 - 0.554_79).abs() < 1e-4) && w[6] > w[7] && w[7] > w[8]);
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        let mut z = Zip::default();
        z.add("x.exr", b"abc").unwrap();
        let z = z.done();
        assert_eq!((&z[..4], z.len()), (&b"PK\x03\x04"[..], 30 + 5 + 3 + 46 + 5 + 22));
        let _ = std::fs::remove_dir_all(&d);
    }
}
