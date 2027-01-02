//! What a file remembers of how it was made: the workflow as it was when its run was queued, in the file itself, as ComfyUI's files have it. A
//! file dropped on the canvas opens it. A backend started with `--disable-metadata` turns it off for its instance.
//!
//! One JSON text (`{"app": "Korat", "version": …, "workflow": {…}}`), where the format has room for words of its own: docs/node-protocol.md
//! says where. It is put in after the file is written, whoever wrote it, in place of what the file remembered before (a video saved as it
//! came). What cannot take it is left as it is: a file is never lost for it.

use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

use serde_json::{Value, json};

/// Before the text where the place is for anybody's words.
const MARK: &str = "korat:";
/// The box of an MP4 or a MOV that is this app's (a UUID of its own; players pass over boxes they do not know).
const BOX: [u8; 16] = [0x6b, 0x6f, 0x72, 0x61, 0x74, 0x2d, 0x4f, 0x72, 0x89, 0x67, 0x69, 0x6e, 0x2d, 0x76, 0x31, 0x00];

/// The text of a workflow.
pub fn text_of(workflow: &Value) -> String {
    json!({"app": "Korat", "version": env!("CARGO_PKG_VERSION"), "workflow": workflow}).to_string()
}

fn workflow_of(text: &str) -> Option<Value> {
    let v: Value = serde_json::from_str(text).ok()?;
    (v["app"] == "Korat" && v["workflow"].is_object()).then(|| v["workflow"].clone())
}

/// Puts a text into a file.
pub fn mark(path: &Path, text: &str) {
    if let Err(e) = put(path, text) {
        eprintln!("{}: how it was made could not be kept in it: {e}", path.display());
    }
}

/// The bytes of a file about to be written, with the text in them.
pub fn with(b: Vec<u8>, text: Option<&str>) -> Vec<u8> {
    text.and_then(|t| marked(&b, Some(t))).unwrap_or(b)
}

/// A file's bytes without what this app keeps in it: what is sent to somebody else's machine does not carry a workflow along.
pub fn without(path: &Path) -> std::io::Result<Vec<u8>> {
    let mut b = std::fs::read(path)?;
    if b.get(4..8) == Some(b"ftyp") {
        if let Some((at, len)) = mp4_box(&mut std::fs::File::open(path)?)? {
            b.drain(at as usize..(at + len) as usize);
        }
        return Ok(b);
    }
    if b.starts_with(b"\x1aE\xdf\xa3") || b.starts_with(b"OggS") {
        if tag_of(path).is_none() {
            return Ok(b);
        }
        let bare = std::env::temp_dir().join(format!("korat-bare-{}-{:x}.{}", std::process::id(), fastrand::u64(..), path.extension().and_then(|e| e.to_str()).unwrap_or("mkv")));
        let ffmpeg = crate::graph::ffmpeg().ok_or_else(|| std::io::Error::other("no ffmpeg"))?;
        let done = crate::proc::command(ffmpeg).args(["-v", "error", "-nostdin", "-y", "-i"]).arg(path).args(["-map", "0", "-map_metadata", "-1", "-map_metadata:s", "-1", "-c", "copy"]).arg(&bare).status();
        let r = if done.is_ok_and(|s| s.success()) { std::fs::read(&bare) } else { Err(std::io::Error::other("its comment could not be taken out")) };
        let _ = std::fs::remove_file(&bare);
        return r;
    }
    Ok(match of_bytes(&b) {
        Some(_) => marked(&b, None).unwrap_or(b),
        None => b,
    })
}

fn put(path: &Path, text: &str) -> std::io::Result<()> {
    let mut head = [0u8; 12];
    let mut f = std::fs::File::open(path)?;
    let n = f.read(&mut head)?;
    if n == head.len() && &head[4..8] == b"ftyp" {
        // (it can be long: only its end is written)
        return mp4_put(path, text);
    }
    if head.starts_with(b"\x1aE\xdf\xa3") || head.starts_with(b"OggS") {
        return tagged(path, text);
    }
    drop(f);
    if !known(&head) {
        return Ok(());
    }
    let b = std::fs::read(path)?;
    match marked(&b, Some(text)) {
        Some(b) => replace(path, |to| std::fs::write(to, &b)),
        None => Ok(()),
    }
}

/// Writes a file anew beside itself first: what is there stays whole until then.
fn replace(path: &Path, write: impl FnOnce(&Path) -> std::io::Result<()>) -> std::io::Result<()> {
    let mut name = std::ffi::OsString::from(".");
    name.push(path.file_name().unwrap_or_default());
    let part = path.with_file_name(name);
    let r = write(&part).and_then(|()| std::fs::rename(&part, path));
    if r.is_err() {
        let _ = std::fs::remove_file(&part);
    }
    r
}

const PNG: &[u8] = b"\x89PNG\r\n\x1a\n";

fn known(head: &[u8]) -> bool {
    head.starts_with(PNG) || head.starts_with(b"\xff\xd8\xff") || (head.starts_with(b"RIFF") && matches!(&head[8..12], b"WEBP" | b"WAVE")) || head.starts_with(b"fLaC") || head.starts_with(b"glTF") || mp3(head)
}

fn mp3(b: &[u8]) -> bool {
    b.starts_with(b"ID3") || (b.len() > 2 && b[0] == 0xff && b[1] & 0xe6 == 0xe2)
}

/// A file's bytes with the text in it in place of the one it has, or with none (`None`: it has no room for it, or is not what it says).
fn marked(b: &[u8], text: Option<&str>) -> Option<Vec<u8>> {
    if b.starts_with(PNG) {
        png_put(b, text)
    } else if b.starts_with(b"\xff\xd8") {
        jpeg_put(b, text)
    } else if b.starts_with(b"RIFF") && b.get(8..12)? == b"WEBP" {
        webp_put(b, text)
    } else if b.starts_with(b"RIFF") {
        wav_put(b, text)
    } else if b.starts_with(b"fLaC") {
        flac_put(b, text)
    } else if b.starts_with(b"glTF") {
        glb_put(b, text)
    } else if mp3(b) {
        Some(mp3_put(b, text))
    } else {
        None
    }
}

/// The workflow a file remembers.
pub fn read(path: &Path) -> Option<Value> {
    let mut f = std::fs::File::open(path).ok()?;
    let mut head = [0u8; 12];
    f.read_exact(&mut head).ok()?;
    if &head[4..8] == b"ftyp" {
        let (at, len) = mp4_box(&mut f).ok()??;
        f.seek(SeekFrom::Start(at)).ok()?;
        let mut b = vec![0; usize::try_from(len).ok().filter(|l| *l < 64 << 20)?];
        f.read_exact(&mut b).ok()?;
        return workflow_of(std::str::from_utf8(b.get(24..)?).ok()?);
    }
    if head.starts_with(b"\x1aE\xdf\xa3") || head.starts_with(b"OggS") {
        return workflow_of(&tag_of(path)?);
    }
    if !known(&head) || f.metadata().ok()?.len() > 1 << 30 {
        return None;
    }
    of_bytes(&std::fs::read(path).ok()?)
}

/// The same of a file's bytes (not of a video or an Ogg).
pub fn of_bytes(b: &[u8]) -> Option<Value> {
    let words = |s: &str| s.strip_prefix(MARK).and_then(workflow_of);
    let text = |b: &[u8]| std::str::from_utf8(b).ok().map(str::to_owned);
    if b.starts_with(PNG) {
        png_chunks(b).find_map(|(kind, data, _)| (kind == b"iTXt").then(|| data.strip_prefix(b"korat\0\0\0\0\0")).flatten()).and_then(text).as_deref().and_then(workflow_of)
    } else if b.starts_with(b"\xff\xd8") {
        let parts: Vec<&[u8]> = jpeg_parts(b).filter(|p| p.0 == 0xfe).filter_map(|p| p.1.strip_prefix(MARK.as_bytes())).collect();
        text(&parts.concat()).as_deref().and_then(workflow_of)
    } else if b.starts_with(b"RIFF") && b.get(8..12)? == b"WEBP" {
        riff(b).find_map(|(kind, data, _)| if kind == b"EXIF" { words(&text(exif_words(data)?)?) } else { None })
    } else if b.starts_with(b"RIFF") {
        riff(b).filter(|(kind, data, _)| kind == b"LIST" && data.starts_with(b"INFO")).find_map(|(_, data, _)| chunks(&data[4..]).find_map(|(k, d, _)| if k == b"ICMT" { words(text(d)?.trim_end_matches('\0')) } else { None }))
    } else if b.starts_with(b"fLaC") {
        flac_blocks(b).filter(|x| x.0 == 4).find_map(|(_, data, _)| comments(data)?.1.into_iter().find_map(|c| words(text(c)?.strip_prefix("COMMENT=")?)))
    } else if b.starts_with(b"glTF") {
        workflow_of(glb_json(b)?.0["asset"]["extras"]["korat"].as_str()?)
    } else if b.starts_with(b"ID3") {
        id3_frames(b).find_map(|(id, data, _)| if id == b"TXXX" { workflow_of(&text(data.strip_prefix(b"\x03korat\0")?)?) } else { None })
    } else {
        None
    }
}

// ---------------------------------------------------------------- pictures

fn be32(b: &[u8], at: usize) -> Option<usize> {
    Some(u32::from_be_bytes(b.get(at..at + 4)?.try_into().ok()?) as usize)
}

fn le32(b: &[u8], at: usize) -> Option<usize> {
    Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?) as usize)
}

/// A PNG's chunks: (kind, data, the whole of it).
fn png_chunks(b: &[u8]) -> impl Iterator<Item = (&[u8], &[u8], &[u8])> {
    let mut at = PNG.len();
    std::iter::from_fn(move || {
        let len = be32(b, at)?;
        let all = b.get(at..at.checked_add(len)?.checked_add(12)?)?;
        at += all.len();
        Some((&all[4..8], &all[8..8 + len], all))
    })
}

fn crc(b: &[u8]) -> u32 {
    !b.iter().fold(!0u32, |c, x| (0..8).fold(c ^ u32::from(*x), |c, _| if c & 1 == 1 { c >> 1 ^ 0xedb8_8320 } else { c >> 1 }))
}

fn png_put(b: &[u8], text: Option<&str>) -> Option<Vec<u8>> {
    let mut out = PNG.to_vec();
    let mut at = PNG.len();
    for (i, (kind, data, all)) in png_chunks(b).enumerate() {
        at += all.len();
        if kind == b"iTXt" && data.starts_with(b"korat\0") {
            continue;
        }
        out.extend(all);
        if i == 0
            && let Some(text) = text
        {
            // (after the header: keyword, not compressed, no language, no translation of the keyword)
            let mut c = b"iTXtkorat\0\0\0\0\0".to_vec();
            c.extend(text.as_bytes());
            out.extend(u32::try_from(c.len() - 4).ok()?.to_be_bytes());
            let sum = crc(&c);
            out.extend(c);
            out.extend(sum.to_be_bytes());
        }
    }
    (at == b.len() && at > PNG.len()).then_some(out)
}

/// A JPEG's segments before the picture's data: (marker, data, where it ends).
fn jpeg_parts(b: &[u8]) -> impl Iterator<Item = (u8, &[u8], usize)> {
    let mut at = 2;
    std::iter::from_fn(move || {
        let (0xff, kind) = (*b.get(at)?, *b.get(at + 1)?) else { return None };
        let len = usize::from(u16::from_be_bytes([*b.get(at + 2)?, *b.get(at + 3)?]));
        let data = b.get(at + 4..at + 2 + len)?;
        if kind == 0xda {
            return None;
        }
        at += 2 + len;
        Some((kind, data, at))
    })
}

fn jpeg_put(b: &[u8], text: Option<&str>) -> Option<Vec<u8>> {
    let ours = |kind: u8, data: &[u8]| kind == 0xfe && data.starts_with(MARK.as_bytes());
    let mut out = b[..2].to_vec();
    let (mut from, mut put) = (2, false);
    for (kind, data, end) in jpeg_parts(b) {
        // (after what says whose format it is)
        if !put && !(0xe0..=0xef).contains(&kind) {
            // (one holds 64 KB: a long text goes on in the next)
            for part in text.into_iter().flat_map(|t| t.as_bytes().chunks(65_000)) {
                out.extend([0xff, 0xfe]);
                out.extend(((MARK.len() + part.len() + 2) as u16).to_be_bytes());
                out.extend(MARK.as_bytes());
                out.extend(part);
            }
            put = true;
        }
        if !ours(kind, data) {
            out.extend(&b[from..end]);
        }
        from = end;
    }
    out.extend(&b[from..]);
    put.then_some(out)
}

/// The chunks of a RIFF file or of a list in one: (kind, data, the whole of it).
fn chunks(b: &[u8]) -> impl Iterator<Item = (&[u8], &[u8], &[u8])> {
    let mut at = 0;
    std::iter::from_fn(move || {
        let len = le32(b, at + 4)?;
        let data = b.get(at + 8..(at + 8).checked_add(len)?)?;
        let all = &b[at..(at + 8 + len + len % 2).min(b.len())];
        at += all.len();
        Some((&all[..4], data, all))
    })
}

fn riff(b: &[u8]) -> impl Iterator<Item = (&[u8], &[u8], &[u8])> {
    chunks(b.get(12..).unwrap_or(&[]))
}

fn chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut c = kind.to_vec();
    c.extend((data.len() as u32).to_le_bytes());
    c.extend(data);
    if data.len() % 2 == 1 {
        c.push(0);
    }
    c
}

fn riff_of(kind: &[u8], parts: &[Vec<u8>]) -> Option<Vec<u8>> {
    let mut out = b"RIFF".to_vec();
    out.extend(u32::try_from(parts.iter().map(Vec::len).sum::<usize>() + 4).ok()?.to_le_bytes());
    out.extend(kind);
    parts.iter().for_each(|p| out.extend(p));
    Some(out)
}

/// An EXIF with a picture's description and nothing else.
fn exif(words: &[u8]) -> Vec<u8> {
    let mut e = b"II*\0\x08\0\0\0\x01\0\x0e\x01\x02\0".to_vec();
    e.extend((words.len() as u32 + 1).to_le_bytes());
    e.extend(26u32.to_le_bytes());
    e.extend([0; 4]);
    e.extend(words);
    e.push(0);
    e
}

fn exif_words(e: &[u8]) -> Option<&[u8]> {
    e.strip_prefix(b"II*\0\x08\0\0\0\x01\0\x0e\x01\x02\0")?;
    let len = le32(e, 14)?;
    e.get(26..(26 + len).checked_sub(1)?)
}

fn webp_put(b: &[u8], text: Option<&str>) -> Option<Vec<u8>> {
    const EXIF: u8 = 0x08;
    let mut parts: Vec<Vec<u8>> = Vec::new();
    for (kind, data, all) in riff(b) {
        match kind {
            // (somebody else's EXIF has no room for this: the picture is this app's, so there is none)
            b"EXIF" => {}
            b"VP8X" => {
                let mut v = all.to_vec();
                *v.get_mut(8)? |= EXIF;
                parts.push(v);
            }
            _ => {
                if parts.is_empty() {
                    // (a plain one becomes an extended one, which says its size and whether it has transparency)
                    let (w, h, clear) = match kind {
                        b"VP8L" => {
                            let bits = le32(data, 1)?;
                            ((bits & 0x3fff) + 1, (bits >> 14 & 0x3fff) + 1, bits >> 28 & 1 == 1)
                        }
                        b"VP8 " => (usize::from(u16::from_le_bytes([*data.get(6)?, *data.get(7)?]) & 0x3fff), usize::from(u16::from_le_bytes([*data.get(8)?, *data.get(9)?]) & 0x3fff), false),
                        _ => return None,
                    };
                    let mut x = vec![EXIF | if clear { 0x10 } else { 0 }, 0, 0, 0];
                    x.extend(&(w as u32 - 1).to_le_bytes()[..3]);
                    x.extend(&(h as u32 - 1).to_le_bytes()[..3]);
                    parts.push(chunk(b"VP8X", &x));
                }
                parts.push(all.to_vec());
            }
        }
    }
    match text {
        Some(text) => parts.push(chunk(b"EXIF", &exif(&[MARK.as_bytes(), text.as_bytes()].concat()))),
        None => parts.iter_mut().filter(|p| p.starts_with(b"VP8X")).for_each(|p| p[8] &= !EXIF),
    }
    riff_of(b"WEBP", &parts)
}

// ---------------------------------------------------------------- sounds

fn wav_put(b: &[u8], text: Option<&str>) -> Option<Vec<u8>> {
    if b.get(8..12)? != b"WAVE" {
        return None;
    }
    let ours = |data: &[u8]| data.starts_with(b"INFO") && chunks(&data[4..]).any(|(k, d, _)| k == b"ICMT" && d.starts_with(MARK.as_bytes()));
    let mut parts: Vec<Vec<u8>> = riff(b).filter(|(kind, data, _)| !(*kind == b"LIST" && ours(data))).map(|x| x.2.to_vec()).collect();
    if let Some(text) = text {
        let mut info = b"INFO".to_vec();
        info.extend(chunk(b"ICMT", &[MARK.as_bytes(), text.as_bytes(), b"\0"].concat()));
        parts.push(chunk(b"LIST", &info));
    }
    riff_of(b"WAVE", &parts)
}

/// A FLAC's blocks before its sound: (kind, data, where it ends).
fn flac_blocks(b: &[u8]) -> impl Iterator<Item = (u8, &[u8], usize)> {
    let (mut at, mut over) = (4, false);
    std::iter::from_fn(move || {
        if over {
            return None;
        }
        let len = be32(b, at)? & 0x00ff_ffff;
        let (kind, data) = (b[at], b.get(at + 4..at + 4 + len)?);
        over = kind & 0x80 != 0;
        at += 4 + len;
        Some((kind & 0x7f, data, at))
    })
}

/// A Vorbis comment: who wrote the file, and its comments.
fn comments(d: &[u8]) -> Option<(&[u8], Vec<&[u8]>)> {
    let one = |at: usize| Some((d.get(at + 4..(at + 4).checked_add(le32(d, at)?)?)?, at + 4 + le32(d, at)?));
    let (vendor, mut at) = one(0)?;
    let n = le32(d, at)?;
    at += 4;
    let mut all = Vec::new();
    for _ in 0..n {
        let (c, next) = one(at)?;
        all.push(c);
        at = next;
    }
    Some((vendor, all))
}

fn flac_put(b: &[u8], text: Option<&str>) -> Option<Vec<u8>> {
    let mut blocks: Vec<(u8, Vec<u8>)> = Vec::new();
    let (mut end, mut said) = (4, None);
    for (kind, data, at) in flac_blocks(b) {
        end = at;
        if kind == 4 { said = Some(data) } else { blocks.push((kind, data.to_vec())) }
    }
    let (vendor, all) = said.and_then(comments).unwrap_or((b"Korat", Vec::new()));
    let own = text.map(|t| [b"COMMENT=", MARK.as_bytes(), t.as_bytes()].concat());
    let ours = [b"COMMENT=", MARK.as_bytes()].concat();
    let all: Vec<&[u8]> = all.into_iter().filter(|c| !c.starts_with(&ours)).chain(own.as_deref()).collect();
    let mut c = Vec::new();
    let mut word = |w: &[u8]| {
        c.extend((w.len() as u32).to_le_bytes());
        c.extend(w);
    };
    word(vendor);
    let mut list = (all.len() as u32).to_le_bytes().to_vec();
    for w in all {
        list.extend((w.len() as u32).to_le_bytes());
        list.extend(w);
    }
    c.extend(list);
    if c.len() >= 1 << 24 {
        return None;
    }
    // (what the sound is like is the first block)
    blocks.insert(1.min(blocks.len()), (4, c));
    let last = blocks.len() - 1;
    let mut out = b"fLaC".to_vec();
    for (i, (kind, data)) in blocks.into_iter().enumerate() {
        out.push(kind | if i == last { 0x80 } else { 0 });
        out.extend(&(data.len() as u32).to_be_bytes()[1..]);
        out.extend(data);
    }
    out.extend(&b[end..]);
    Some(out)
}

/// A length as ID3 has it: seven bits a byte.
fn seven(b: &[u8], at: usize) -> Option<usize> {
    Some(b.get(at..at + 4)?.iter().fold(0, |n, x| n << 7 | usize::from(x & 0x7f)))
}

fn sevens(n: usize) -> [u8; 4] {
    [n >> 21, n >> 14, n >> 7, n].map(|x| (x & 0x7f) as u8)
}

/// The frames of an ID3v2.3 or 2.4 tag at a file's start: (kind, data, the whole of it).
fn id3_frames(b: &[u8]) -> impl Iterator<Item = (&[u8], &[u8], &[u8])> {
    let (version, len) = (b.get(3).copied().unwrap_or(0), seven(b, 6).unwrap_or(0));
    let mut at = 10;
    std::iter::from_fn(move || {
        if !b.starts_with(b"ID3") || !matches!(version, 3 | 4) || at + 10 > 10 + len || b.get(at) == Some(&0) {
            return None;
        }
        let n = if version == 4 { seven(b, at + 4)? } else { be32(b, at + 4)? };
        let all = b.get(at..at.checked_add(10)?.checked_add(n)?)?;
        at += all.len();
        Some((&all[..4], &all[10..], all))
    })
}

fn mp3_put(b: &[u8], text: Option<&str>) -> Vec<u8> {
    let tag = b.starts_with(b"ID3");
    let version = if tag && b.get(3) == Some(&3) { 3 } else { 4 };
    let sound = if tag { seven(b, 6).map_or(b.len(), |n| (10 + n).min(b.len())) } else { 0 };
    let mut frames: Vec<u8> = id3_frames(b).filter(|(id, data, _)| !(*id == b"TXXX" && data.starts_with(b"\x03korat\0"))).flat_map(|x| x.2.to_vec()).collect();
    if let Some(text) = text {
        let own = [b"\x03korat\0", text.as_bytes()].concat();
        frames.extend(b"TXXX");
        frames.extend(if version == 4 { sevens(own.len()) } else { (own.len() as u32).to_be_bytes() });
        frames.extend([0, 0]);
        frames.extend(own);
    }
    let mut out = vec![b'I', b'D', b'3', version, 0, 0];
    out.extend(sevens(frames.len()));
    out.extend(frames);
    out.extend(&b[sound..]);
    out
}

// ---------------------------------------------------------------- 3D models

/// A GLB's JSON, and what comes after that chunk.
fn glb_json(b: &[u8]) -> Option<(Value, &[u8])> {
    let len = le32(b, 12)?;
    if b.get(16..20)? != b"JSON" {
        return None;
    }
    Some((serde_json::from_slice(b.get(20..20 + len)?).ok()?, &b[20 + len..]))
}

fn glb_put(b: &[u8], text: Option<&str>) -> Option<Vec<u8>> {
    let (mut v, rest) = glb_json(b)?;
    let extras = v["asset"].as_object_mut()?.entry("extras").or_insert_with(|| json!({})).as_object_mut()?;
    match text {
        Some(text) => extras.insert("korat".into(), json!(text)),
        None => extras.remove("korat"),
    };
    let mut j = v.to_string().into_bytes();
    while j.len() % 4 != 0 {
        j.push(b' ');
    }
    let mut out = b[..8].to_vec();
    out.extend(u32::try_from(20 + j.len() + rest.len()).ok()?.to_le_bytes());
    out.extend((j.len() as u32).to_le_bytes());
    out.extend(b"JSON");
    out.extend(j);
    out.extend(rest);
    Some(out)
}

// ---------------------------------------------------------------- videos

/// Where this app's box is in an MP4: (at, length).
fn mp4_box(f: &mut std::fs::File) -> std::io::Result<Option<(u64, u64)>> {
    let end = f.metadata()?.len();
    let mut at = 0u64;
    while at + 8 <= end {
        f.seek(SeekFrom::Start(at))?;
        let mut h = [0u8; 24];
        let n = f.read(&mut h)?;
        if n < 8 {
            break;
        }
        let len = match u32::from_be_bytes([h[0], h[1], h[2], h[3]]) {
            0 => end - at,
            1 if n >= 16 => u64::from_be_bytes([h[8], h[9], h[10], h[11], h[12], h[13], h[14], h[15]]),
            l => u64::from(l),
        };
        if len < 8 || at.checked_add(len).is_none_or(|e| e > end) {
            break;
        }
        if &h[4..8] == b"uuid" && h[8..24] == BOX {
            return Ok(Some((at, len)));
        }
        at += len;
    }
    Ok(None)
}

fn mp4_put(path: &Path, text: &str) -> std::io::Result<()> {
    let mut f = std::fs::OpenOptions::new().read(true).write(true).open(path)?;
    let end = f.metadata()?.len();
    match mp4_box(&mut f)? {
        // (it is what this app put last)
        Some((at, len)) if at + len == end => f.set_len(at)?,
        // (moved into the middle by something else: it is one to pass over now)
        Some((at, _)) => {
            f.seek(SeekFrom::Start(at + 4))?;
            f.write_all(b"free")?;
        }
        None => {}
    }
    // (a last box "to the end of the file" would take this in: such a file is left as it is)
    let mut at = 0u64;
    let end = f.metadata()?.len();
    while at + 8 <= end {
        f.seek(SeekFrom::Start(at))?;
        let mut h = [0u8; 16];
        let n = f.read(&mut h)?;
        let len = match u32::from_be_bytes([h[0], h[1], h[2], h[3]]) {
            0 => return Ok(()),
            1 if n >= 16 => u64::from_be_bytes([h[8], h[9], h[10], h[11], h[12], h[13], h[14], h[15]]),
            l => u64::from(l),
        };
        if len < 8 {
            return Ok(());
        }
        at = at.saturating_add(len);
    }
    if at != end {
        return Ok(());
    }
    let Ok(len) = u32::try_from(24 + text.len()) else { return Ok(()) };
    let mut b = len.to_be_bytes().to_vec();
    b.extend(b"uuid");
    b.extend(BOX);
    b.extend(text.as_bytes());
    f.seek(SeekFrom::End(0))?;
    f.write_all(&b)
}

/// In an Ogg the comments are its stream's, in the others the file's.
fn ogg(path: &Path) -> bool {
    let mut head = [0u8; 4];
    std::fs::File::open(path).and_then(|mut f| f.read_exact(&mut head)).is_ok() && &head == b"OggS"
}

/// WebM, Matroska and Ogg: ffmpeg writes the comment (it made the file); without it the file stays as it is.
fn tagged(path: &Path, text: &str) -> std::io::Result<()> {
    let Some(ffmpeg) = crate::graph::ffmpeg() else { return Ok(()) };
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("mkv").to_owned();
    let words = std::env::temp_dir().join(format!("korat-origin-{}-{:x}.txt", std::process::id(), fastrand::u64(..)));
    // (a file of tags: on a command line a long workflow has no room)
    let said: String = [MARK, text].concat().chars().flat_map(|c| if matches!(c, '=' | ';' | '#' | '\\' | '\n') { vec!['\\', c] } else { vec![c] }).collect();
    std::fs::write(&words, format!(";FFMETADATA1\ncomment={said}\n"))?;
    let part = path.with_file_name(format!(".{:x}.{ext}", fastrand::u64(..)));
    let done = crate::proc::command(ffmpeg).args(["-v", "error", "-nostdin", "-y", "-i"]).arg(path).args(["-f", "ffmetadata", "-i"]).arg(&words).args(["-map", "0", if ogg(path) { "-map_metadata:s:0" } else { "-map_metadata" }, "1:g", "-c", "copy"]).arg(&part).status();
    let _ = std::fs::remove_file(&words);
    if done.is_ok_and(|s| s.success()) {
        return std::fs::rename(&part, path);
    }
    let _ = std::fs::remove_file(&part);
    Ok(())
}

fn tag_of(path: &Path) -> Option<String> {
    let out = crate::proc::command(crate::graph::ffmpeg()?).args(["-v", "error", "-nostdin", "-i"]).arg(path).args(["-map_metadata", if ogg(path) { "0:s:0" } else { "0:g" }, "-f", "ffmetadata", "-"]).output().ok()?;
    let all = String::from_utf8(out.stdout).ok()?;
    let at = all.lines().position(|l| l.get(..8).is_some_and(|k| k.eq_ignore_ascii_case("comment=")))?;
    let rest = all.lines().skip(at).collect::<Vec<_>>().join("\n");
    let mut said = String::new();
    let mut it = rest[8..].chars();
    while let Some(c) = it.next() {
        match c {
            '\\' => said.extend(it.next()),
            '\n' => break,
            c => said.push(c),
        }
    }
    said.strip_prefix(MARK).map(str::to_owned)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn picture() -> image::RgbaImage {
        image::RgbaImage::from_fn(33, 17, |x, y| image::Rgba([x as u8 * 7, y as u8 * 9, 128, if x > 20 { 90 } else { 255 }]))
    }

    fn file(ext: &str, b: &[u8]) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!("korat-origin-test-{}-{:x}.{ext}", std::process::id(), fastrand::u64(..)));
        std::fs::write(&p, b).unwrap();
        p
    }

    /// Puts it in twice, with the second in place of the first, and gives the file's bytes.
    fn twice(ext: &str, b: &[u8]) -> Vec<u8> {
        let p = file(ext, b);
        assert_eq!(read(&p), None, "{ext}: nothing yet");
        let long = json!({"nodes": [{"text": "猫 \"=;#\\ \n".repeat(200)}]});
        for w in [json!({"nodes": [1]}), long.clone()] {
            mark(&p, &text_of(&w));
            assert_eq!(read(&p).as_ref(), Some(&w), "{ext}");
        }
        let one = std::fs::metadata(&p).unwrap().len();
        mark(&p, &text_of(&long));
        assert_eq!(std::fs::metadata(&p).unwrap().len(), one, "{ext}: it does not grow");
        let out = std::fs::read(&p).unwrap();
        // (and out of it again)
        let bare = without(&p).unwrap();
        // (a model of the app's own says what wrote it in any case)
        let named = |b: &[u8]| b.windows(5).filter(|w| *w == b"korat" || *w == b"Korat").count();
        assert_eq!(named(&bare), named(b), "{ext}: nothing of it goes along");
        std::fs::write(&p, &bare).unwrap();
        assert_eq!(read(&p), None, "{ext}");
        let _ = std::fs::remove_file(&p);
        out
    }

    fn encoded(f: image::ImageFormat) -> Vec<u8> {
        let mut b = std::io::Cursor::new(Vec::new());
        let img = image::DynamicImage::ImageRgba8(picture());
        if f == image::ImageFormat::Jpeg { img.to_rgb8().write_to(&mut b, f) } else { img.write_to(&mut b, f) }.unwrap();
        b.into_inner()
    }

    #[test]
    fn pictures_remember_and_stay_what_they_are() {
        for (ext, f) in [("png", image::ImageFormat::Png), ("webp", image::ImageFormat::WebP), ("jpg", image::ImageFormat::Jpeg)] {
            let was = encoded(f);
            let now = twice(ext, &was);
            let pixels = |b: &[u8]| image::load_from_memory(b).unwrap().to_rgba8();
            assert!(pixels(&was) == pixels(&now), "{ext}");
        }
        // (as our own PNGs are written)
        let was = crate::imgops::png_rgba(33, 17, picture().as_raw());
        assert!(image::load_from_memory(&twice("png", &was)).unwrap().to_rgba8() == picture());
    }

    #[test]
    fn a_long_text_fits_into_a_jpeg() {
        let p = file("jpg", &encoded(image::ImageFormat::Jpeg));
        let long = json!({"nodes": "猫".repeat(70_000)});
        mark(&p, &text_of(&long));
        assert_eq!(read(&p), Some(long));
        assert!(image::open(&p).is_ok());
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn sounds_and_models_remember() {
        let pcm = crate::graph::Pcm { rate: 8000, ch: vec![(0..999).map(|i| (i as f32 * 0.1).sin() * 0.3).collect()] };
        let was = crate::graph::wav_bytes(&pcm);
        let now = twice("wav", &was);
        assert_eq!(&now[12..12 + was.len() - 12], &was[12..], "the sound first, as it was");
        // (a FLAC's blocks: what it is like, comments there were, a frame)
        let mut flac = b"fLaC\x00\x00\x00\x22".to_vec();
        flac.extend([7; 34]);
        flac.extend(b"\x84\x00\x00\x18\x04\0\0\0abcd\x01\0\0\0\x08\0\0\0TITLE=me\xff\xf8sound");
        let now = twice("flac", &flac);
        assert!(now.ends_with(b"\xff\xf8sound") && now.windows(8).any(|w| w == b"TITLE=me") && now[4..42] == flac[4..42]);
        let mp3 = [&b"\xff\xfb\x90\x00"[..], &[1; 40]].concat();
        let now = twice("mp3", &mp3);
        assert!(now.starts_with(b"ID3\x04") && now.ends_with(&mp3));
        let old = [&b"ID3\x03\0\0\0\0\0\x0eTIT2\0\0\0\x04\0\0\0abc"[..], &mp3].concat();
        let now = twice("mp3", &old);
        assert!(now.starts_with(b"ID3\x03") && now[10..24] == old[10..24] && now.ends_with(&mp3), "what else its tag says stays");
        let p = file("glb", b"");
        crate::mesh::save(&crate::mesh::shapes::shape(0, [1.0; 3], 8), &p).unwrap();
        let was = std::fs::read(&p).unwrap();
        let now = twice("glb", &was);
        let q = file("glb", &now);
        assert_eq!(crate::mesh::load(&q).unwrap().faces(), crate::mesh::load(&p).unwrap().faces());
        let _ = (std::fs::remove_file(&p), std::fs::remove_file(&q));
    }

    #[test]
    fn videos_remember_at_their_end() {
        let mp4 = [&b"\0\0\0\x10ftypisom\0\0\0\0\0\0\0\x0cmdatabcd\0\0\0\x08moov"[..]].concat();
        let now = twice("mp4", &mp4);
        assert!(now.starts_with(&mp4), "what plays is as it was");
        // (its last box goes to the end of the file: nothing can come after it)
        let open = b"\0\0\0\x10ftypisom\0\0\0\0\0\0\0\0mdatabcd";
        let p = file("mp4", open);
        mark(&p, &text_of(&json!({})));
        assert_eq!(std::fs::read(&p).unwrap(), open);
        let _ = std::fs::remove_file(&p);
    }

    /// Those ffmpeg writes (where there is one).
    #[test]
    fn webm_and_ogg_remember_by_their_comment() {
        let Some(ffmpeg) = crate::graph::ffmpeg() else { return };
        for (ext, input, codec) in [("webm", "testsrc=s=64x48:d=1:r=5", ["-c:v", "libvpx-vp9"]), ("mkv", "testsrc=s=64x48:d=1:r=5", ["-c:v", "libx264"]), ("opus", "sine=d=1", ["-c:a", "libopus"])] {
            let p = file(ext, b"");
            let made = crate::proc::command(&ffmpeg).args(["-v", "error", "-nostdin", "-y", "-f", "lavfi", "-i", input]).args(codec).arg(&p).status();
            assert!(made.unwrap().success(), "{ext}");
            let was = std::fs::read(&p).unwrap();
            let now = twice(ext, &was);
            assert!(now.len() > was.len(), "{ext}");
            let _ = std::fs::remove_file(&p);
        }
    }

    /// What is broken, cut off or something else is left as it is, and remembers nothing.
    #[test]
    fn what_is_no_such_file_is_left_alone() {
        let whole = [("png", encoded(image::ImageFormat::Png)), ("webp", encoded(image::ImageFormat::WebP)), ("jpg", encoded(image::ImageFormat::Jpeg)), ("wav", crate::graph::wav_bytes(&crate::graph::Pcm { rate: 8000, ch: vec![vec![0.0; 50]] }))];
        for (ext, b) in &whole {
            for cut in [0, 3, 9, 13, 20, 29] {
                let p = file(ext, &b[..cut]);
                mark(&p, &text_of(&json!({"nodes": []})));
                let _ = read(&p);
                let _ = std::fs::remove_file(&p);
            }
        }
        for b in [&b"glTF\x02\0\0\0\xff\xff\xff\xff\xff\xff\xff\xffJSON"[..], b"fLaC\x84\xff\xff\xff", b"ID3\x04\0\0\x7f\x7f\x7f\x7fTXXX\x7f\x7f\x7f\x7f", b"plain words", b"\x89PNG\r\n\x1a\n\xff\xff\xff\xffIHDR"] {
            let _ = (marked(b, Some("x")), marked(b, None), of_bytes(b));
        }
    }
}
