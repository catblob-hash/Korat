//! What of ZIP the files here need (3MF, SOG and USDZ are ZIPs): files read by name, stored or deflated, and written; and
//! the other ways things are packed in them.

use std::io::{Read, Write};

/// What a ZIP may unpack to at most.
const MOST: u64 = 1 << 31;

fn n16(b: &[u8], at: usize) -> Option<usize> {
    Some(u16::from_le_bytes(b.get(at..at + 2)?.try_into().ok()?) as usize)
}
fn n32(b: &[u8], at: usize) -> Option<usize> {
    Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?) as usize)
}

/// A file of a ZIP: its name, how long it says it is, how it is packed, and that.
pub struct Entry<'a> {
    pub name: String,
    pub size: u64,
    way: usize,
    data: &'a [u8],
}

/// What is in a ZIP, nothing unpacked.
pub fn list(b: &[u8]) -> Result<Vec<Entry<'_>>, String> {
    const BROKEN: &str = "ZIP 坏了";
    let from = b.len().saturating_sub(66_000);
    let end = b[from..].windows(4).rposition(|w| w == b"PK\x05\x06").ok_or(BROKEN)? + from;
    let (count, mut at) = (n16(b, end + 10).ok_or(BROKEN)?, n32(b, end + 16).ok_or(BROKEN)?);
    let mut out = Vec::new();
    for _ in 0..count {
        if b.get(at..at + 4) != Some(b"PK\x01\x02") {
            return Err(BROKEN.into());
        }
        let f = |k: usize| n16(b, at + k).ok_or(BROKEN);
        let (way, name, extra, note) = (f(10)?, f(28)?, f(30)?, f(32)?);
        let (packed, size, head) = (n32(b, at + 20).ok_or(BROKEN)?, n32(b, at + 24).ok_or(BROKEN)?, n32(b, at + 42).ok_or(BROKEN)?);
        let named = String::from_utf8_lossy(b.get(at + 46..at + 46 + name).ok_or(BROKEN)?).into_owned();
        at += 46 + name + extra + note;
        if named.ends_with('/') {
            continue;
        }
        let start = head + 30 + n16(b, head + 26).ok_or(BROKEN)? + n16(b, head + 28).ok_or(BROKEN)?;
        out.push(Entry { name: named, size: size as u64, way, data: b.get(start..start.saturating_add(packed)).ok_or(BROKEN)? });
    }
    Ok(out)
}

impl Entry<'_> {
    pub fn unpack(&self) -> Result<Vec<u8>, String> {
        match self.way {
            0 => Ok(self.data.to_vec()),
            8 => inflate(flate2::read::DeflateDecoder::new(self.data)),
            w => Err(format!("ZIP 里的 {} 用了不认识的压缩（{w}）", self.name)),
        }
    }
}

/// The files of a ZIP, by name, unpacked.
pub fn read(b: &[u8]) -> Result<Vec<(String, Vec<u8>)>, String> {
    let mut left = MOST;
    let mut out = Vec::new();
    for e in list(b)? {
        let bytes = e.unpack()?;
        left = left.checked_sub(bytes.len() as u64).ok_or("ZIP 里的东西太大")?;
        out.push((e.name, bytes));
    }
    Ok(out)
}

fn inflate(r: impl Read) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    r.take(MOST).read_to_end(&mut out).map_err(|e| format!("解压失败：{e}"))?;
    Ok(out)
}

pub fn gunzip(b: &[u8]) -> Result<Vec<u8>, String> {
    inflate(flate2::read::MultiGzDecoder::new(b))
}

/// What a Zstandard frame holds, which has to be so many bytes.
pub fn unzstd(b: &[u8], size: usize) -> Result<Vec<u8>, String> {
    let bad = || "解压失败：Zstandard 坏了".to_owned();
    let mut out = Vec::new();
    ruzstd::decoding::StreamingDecoder::new(b).map_err(|_| bad())?.take(size as u64).read_to_end(&mut out).map_err(|_| bad())?;
    if out.len() == size { Ok(out) } else { Err(bad()) }
}

pub fn gzip(b: &[u8]) -> Vec<u8> {
    let mut e = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    // (writing into memory does not fail)
    let _ = e.write_all(b);
    e.finish().unwrap_or_default()
}

/// A ZIP of files.
pub fn write(files: &[(&str, &[u8])]) -> Vec<u8> {
    let (mut out, mut list) = (Vec::new(), Vec::new());
    for (name, bytes) in files {
        let mut e = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
        let _ = e.write_all(bytes);
        let packed = e.finish().unwrap_or_default();
        let mut crc = flate2::Crc::new();
        crc.update(bytes);
        let mut head = Vec::new();
        // (version 2.0, no flags, deflate, midnight of 1980-01-01: the same scene makes the same bytes)
        for v in [20u16, 0, 8, 0, 33] {
            head.extend(v.to_le_bytes());
        }
        for v in [crc.sum(), packed.len() as u32, bytes.len() as u32] {
            head.extend(v.to_le_bytes());
        }
        head.extend((name.len() as u16).to_le_bytes());
        head.extend(0u16.to_le_bytes());
        let at = out.len() as u32;
        out.extend(b"PK\x03\x04");
        out.extend(&head);
        out.extend(name.as_bytes());
        out.extend(&packed);
        list.extend(b"PK\x01\x02");
        list.extend(20u16.to_le_bytes());
        list.extend(&head);
        list.extend([0u8; 10]);
        list.extend(at.to_le_bytes());
        list.extend(name.as_bytes());
    }
    let (at, size, n) = (out.len() as u32, list.len() as u32, files.len() as u16);
    out.extend(list);
    out.extend(b"PK\x05\x06\0\0\0\0");
    out.extend(n.to_le_bytes());
    out.extend(n.to_le_bytes());
    out.extend(size.to_le_bytes());
    out.extend(at.to_le_bytes());
    out.extend(0u16.to_le_bytes());
    out
}
