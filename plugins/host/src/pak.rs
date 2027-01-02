//! Compressed model files: FILE.korat holds every byte of FILE in less room (the format: engine/src/runtime/datapath/codec/pak/pak.h). It is the model from
//! then on, under FILE's name, whether FILE is still there or not. Everything here that looks for a model's file, lists a folder or reads a header goes through
//! this: names stay the originals', and only what lies in the file as it is can be read (headers, small tensors, tokenizers). Weights are decoded by the
//! engine, on the GPU; no program of these does.

use std::fs::File;
use std::io::{Error, ErrorKind, Read, Result, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub const EXT: &str = "korat";
pub const HEAD: usize = 112;

/// The head of a compressed file: what of it is asked here.
#[derive(Debug, Clone, PartialEq)]
pub struct Head {
    /// the original's size and when it was written last, ns since 1970
    pub src_bytes: u64,
    pub src_mtime: i64,
    /// of the original's bytes
    pub hash: String,
    pub bytes: u64,
    dir_off: u64,
    nraw: u32,
}

/// FILE.korat of FILE
pub fn beside(p: &Path) -> PathBuf {
    let mut n = p.as_os_str().to_owned();
    n.push(".");
    n.push(EXT);
    n.into()
}

/// Reads a compressed file's head; none: another kind of file, or one cut short.
fn head(p: &Path) -> Option<Head> {
    let mut f = File::open(p).ok()?;
    let mut b = [0u8; HEAD];
    f.read_exact(&mut b).ok()?;
    let u = |at: usize| u64::from_le_bytes(b[at..at + 8].try_into().unwrap());
    let h = Head { src_bytes: u(16), hash: format!("{:016x}{:016x}", u(24), u(32)), src_mtime: u(40) as i64, bytes: u(48), dir_off: u(56), nraw: u(96) as u32 };
    (&b[..8] == b"KORATPAK" && f.metadata().ok()?.len() == h.bytes).then_some(h)
}

pub fn ns(t: SystemTime) -> i64 {
    match t.duration_since(UNIX_EPOCH) {
        Ok(d) => d.as_nanos() as i64,
        Err(e) => -(e.duration().as_nanos() as i64),
    }
}

/// The compressed file that is the model `p`: FILE.korat, unless a FILE lies there that is another than the one it was made of (as the engine sees it:
/// pak.cpp `stands_for`).
pub fn of(p: &Path) -> Option<(PathBuf, Head)> {
    let q = beside(p);
    // (most models have none: no more than one look at the folder)
    std::fs::metadata(&q).ok().filter(|m| m.is_file())?;
    let h = head(&q)?;
    match std::fs::metadata(p) {
        Ok(m) => (m.len() == h.src_bytes && m.modified().is_ok_and(|t| ns(t) == h.src_mtime)).then_some((q, h)),
        Err(_) => Some((q, h)),
    }
}

/// Whether a model's file is there, compressed or not.
pub fn is_file(p: impl AsRef<Path>) -> bool {
    let p = p.as_ref();
    p.is_file() || of(p).is_some()
}

/// The size a model has (not that of the compressed file), and when the file that holds it was written.
pub fn stamp(p: impl AsRef<Path>) -> Option<(u64, Option<SystemTime>)> {
    let p = p.as_ref();
    if let Some((q, h)) = of(p) {
        return Some((h.src_bytes, std::fs::metadata(q).ok()?.modified().ok()));
    }
    let m = std::fs::metadata(p).ok()?;
    Some((m.len(), m.modified().ok()))
}

pub fn len(p: impl AsRef<Path>) -> u64 {
    stamp(p).map_or(0, |s| s.0)
}

/// Bytes on the drive.
pub fn on_disk(p: impl AsRef<Path>) -> u64 {
    let p = p.as_ref();
    of(p).map_or_else(|| std::fs::metadata(p).map_or(0, |m| m.len()), |(_, h)| h.bytes)
}

/// What lies in a folder, each model once and under its own name: FILE for FILE.korat.
pub fn list(dir: impl AsRef<Path>) -> Vec<PathBuf> {
    let mut all: Vec<PathBuf> = std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path()).collect();
    let there: std::collections::HashSet<PathBuf> = all.iter().cloned().collect();
    all.retain_mut(|p| {
        if p.extension().is_none_or(|x| x != EXT) {
            return true;
        }
        *p = p.with_extension("");
        !there.contains(p) && of(p).is_some()
    });
    all
}

/// A model's file, read as the original.
pub struct Reader {
    f: File,
    /// of a compressed one: the original's bytes that lie in it as they are (where they are in the original, how many, where in it), and where reading stands
    raw: Option<Vec<[u64; 3]>>,
    at: u64,
    len: u64,
}

pub fn open(p: impl AsRef<Path>) -> Result<Reader> {
    let p = p.as_ref();
    let Some((q, h)) = of(p) else {
        let f = File::open(p)?;
        let m = f.metadata()?;
        if !m.is_file() {
            return Err(ErrorKind::InvalidInput.into());
        }
        return Ok(Reader { f, raw: None, at: 0, len: m.len() });
    };
    let mut f = File::open(q)?;
    f.seek(SeekFrom::Start(h.dir_off))?;
    if h.dir_off > h.bytes || u64::from(h.nraw) * 24 > h.bytes - h.dir_off {
        return Err(ErrorKind::InvalidData.into());
    }
    let mut b = vec![0u8; h.nraw as usize * 24];
    f.read_exact(&mut b)?;
    let raw = b.chunks_exact(24).map(|e| [0, 8, 16].map(|i| u64::from_le_bytes(e[i..i + 8].try_into().unwrap()))).collect();
    Ok(Reader { f, raw: Some(raw), at: 0, len: h.src_bytes })
}

impl Reader {
    /// The model's size.
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> u64 {
        self.len
    }

    /// The file itself, where it is not a compressed one.
    pub fn plain(&self) -> Option<&File> {
        self.raw.is_none().then_some(&self.f)
    }

    /// Up to `to.len()` bytes from this place on, several readers side by side; 0 at the end.
    pub fn read_at(&self, to: &mut [u8], at: u64) -> Result<usize> {
        let Some(raw) = &self.raw else { return read_at(&self.f, to, at) };
        if at >= self.len || to.is_empty() {
            return Ok(0);
        }
        let (from, left) = lies(raw, at)?;
        let left = usize::try_from(left).unwrap_or(usize::MAX).min(to.len());
        read_at(&self.f, &mut to[..left], from)
    }
}

/// Where a byte of the original lies in the compressed file, and how many behind it do too.
fn lies(raw: &[[u64; 3]], at: u64) -> Result<(u64, u64)> {
    let k = raw.partition_point(|e| e[0] <= at);
    let coded = || Error::new(ErrorKind::Unsupported, "coded weights: only the engine reads them");
    let [src, n, from] = *raw[..k].last().ok_or_else(coded)?;
    let into = at - src;
    if into >= n { Err(coded()) } else { Ok((from.checked_add(into).ok_or_else(coded)?, n - into)) }
}

pub(crate) fn read_at(f: &File, to: &mut [u8], at: u64) -> Result<usize> {
    #[cfg(unix)]
    return std::os::unix::fs::FileExt::read_at(f, to, at);
    #[cfg(windows)]
    return std::os::windows::fs::FileExt::seek_read(f, to, at);
    #[cfg(not(any(unix, windows)))]
    return { let _ = (f, to, at); Err(ErrorKind::Unsupported.into()) };
}

impl Read for Reader {
    fn read(&mut self, to: &mut [u8]) -> Result<usize> {
        let Some(raw) = &self.raw else { return self.f.read(to) };
        if self.at >= self.len || to.is_empty() {
            return Ok(0);
        }
        let (from, left) = lies(raw, self.at)?;
        let left = usize::try_from(left).unwrap_or(usize::MAX).min(to.len());
        self.f.seek(SeekFrom::Start(from))?;
        let got = self.f.read(&mut to[..left])?;
        self.at += got as u64;
        Ok(got)
    }
}

impl Seek for Reader {
    fn seek(&mut self, to: SeekFrom) -> Result<u64> {
        if self.raw.is_none() {
            return self.f.seek(to);
        }
        let (from, d) = match to {
            SeekFrom::Start(n) => (n, 0),
            SeekFrom::End(d) => (self.len, d),
            SeekFrom::Current(d) => (self.at, d),
        };
        self.at = from.checked_add_signed(d).ok_or_else(|| Error::from(ErrorKind::InvalidInput))?;
        Ok(self.at)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A compressed file: "header" and "tail" as they are, 100 bytes of weights between them coded in 10.
    pub(crate) fn packed(raw: &[[u64; 3]], len: u64) -> Vec<u8> {
        let mut b = vec![0u8; 112];
        b[..8].copy_from_slice(b"KORATPAK");
        b.extend(b"header..........tail");
        let at = b.len() as u64;
        b.extend(raw.iter().flatten().flat_map(|v| v.to_le_bytes()));
        let all = b.len() as u64;
        for (k, v) in [(16, len), (48, all), (56, at), (96, raw.len() as u64)] { b[k..k + 8].copy_from_slice(&v.to_le_bytes()); }
        b
    }

    #[test]
    fn what_lies_in_a_compressed_file_as_it_is() {
        let dir = std::env::temp_dir().join(format!("korat-plugin-packed-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("m.gguf");
        assert!(!is_file(&p) && open(&p).is_err());
        std::fs::write(beside(&p), packed(&[[0, 6, 112], [106, 4, 128]], 110)).unwrap();
        let f = open(&p).unwrap();
        let len = f.len();
        let read = |at: u64, n: usize| { let mut b = vec![0; n]; f.read_at(&mut b, at).map(|n| String::from_utf8(b[..n].to_vec()).unwrap()).map_err(|e| e.kind()) };
        assert_eq!((is_file(&p), len, f.plain().is_none()), (true, 110, true));
        assert_eq!((read(0, 99), read(4, 1), read(106, 9), read(109, 9)), (Ok("header".into()), Ok("e".into()), Ok("tail".into()), Ok("l".into())));
        assert_eq!((read(6, 1), read(105, 1), read(110, 1), read(u64::MAX, 1)), (Err(ErrorKind::Unsupported), Err(ErrorKind::Unsupported), Ok(String::new()), Ok(String::new())));
        // (one cut short, one whose lists lie elsewhere, another kind of file)
        let good = packed(&[[0, 6, 112]], 6);
        let mut far = good.clone();
        far[96..100].copy_from_slice(&u32::MAX.to_le_bytes());
        for bad in [good[..good.len() - 1].to_vec(), far, b"MZ".to_vec()] {
            std::fs::write(beside(&p), bad).unwrap();
            assert!(open(&p).is_err());
        }
        // (the file itself goes first)
        std::fs::write(&p, b"plain").unwrap();
        assert!(open(&p).is_ok_and(|f| f.len() == 5 && f.plain().is_some()));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
