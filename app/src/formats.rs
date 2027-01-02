//! What a file is, whoever made it: by its first bytes, by what its name or address says, by the type it was sent with.
//! One place for it: what an API's answer holds, what a node hands on and what the previews draw go by it.

use serde_json::Value;

use crate::graph::Ty;
use crate::mesh::{pose, zip};
use crate::{outputs, sound};

/// What is known of a file besides its bytes.
#[derive(Clone, Copy, Debug, Default)]
pub struct Hint<'a> {
    /// the type it was sent with, parameters and all (`audio/L16;rate=24000`)
    pub mime: &'a str,
    /// its name, or its address, or what its format is called where it was asked for (`pcm_24000`)
    pub name: &'a str,
    /// a sound's samples a second and channels, where they are said beside it (raw samples do not say)
    pub rate: Option<u32>,
    pub channels: Option<u16>,
}

/// A file as the nodes take it.
#[derive(Clone, Debug, PartialEq)]
pub struct Told {
    pub ty: Ty,
    /// what its name ends with
    pub ext: String,
    /// as it came; raw samples as a WAV
    pub bytes: Vec<u8>,
}

/// What `bytes` are.
pub fn tell(bytes: Vec<u8>, hint: &Hint) -> Told {
    // (raw samples may begin as anything does: only what cannot be chance says they are something else)
    if let Some(raw) = sound::raw_of(hint.mime, hint.name)
        && ![b"RIFF", b"OggS", b"fLaC", b"ID3\x03", b"ID3\x04", b".snd", b"FORM", b"caff", b"\x89PNG", b"glTF", b"%PDF", b"MThd"].iter().any(|t| bytes.starts_with(&t[..]))
    {
        let raw = sound::Raw { rate: hint.rate.filter(|r| *r > 0).or(raw.rate), channels: hint.channels.filter(|c| *c > 0).or(raw.channels), ..raw };
        return Told { ty: Ty::Audio, ext: "wav".into(), bytes: raw.wav(&bytes) };
    }
    let name = hint.name.split(['?', '#']).next().unwrap_or_default();
    let said = name.rsplit('/').next().and_then(|n| n.rsplit_once('.')).map(|(_, e)| e.to_ascii_lowercase()).filter(|e| (1..=8).contains(&e.len()) && e.chars().all(|c| c.is_ascii_alphanumeric()));
    let ext = ending_of(&bytes, said, hint.mime);
    Told { ty: ty_of(&ext, &bytes), ext, bytes }
}

/// The kind of a file by its ending; by what is in it where that says too little (a `.ply` by its header, points of bodies
/// in JSON, a skeleton's turns in an `.npz`).
pub fn ty_of(ext: &str, bytes: &[u8]) -> Ty {
    if outputs::IMAGE.contains(&ext) {
        return Ty::Image;
    }
    match ext {
        "ply" => return if bytes[..bytes.len().min(4096)].windows(6).any(|w| w == b"f_dc_0") { Ty::Splat } else { Ty::Mesh },
        "json" if serde_json::from_slice(bytes).ok().and_then(|v| pose::json(&v, false)).is_some() => return Ty::Motion,
        "npz" | "npy" if pose::read(bytes, ext).is_ok() => return Ty::Motion,
        "json" | "npz" | "npy" => return Ty::File,
        _ => {}
    }
    let path = std::path::PathBuf::from(format!("a.{ext}"));
    outputs::played(&path).or_else(|| outputs::kind_of_file(&path)).unwrap_or(Ty::File)
}

/// A value of a JSON answer that is a result by itself and no text (a skeleton's points): as a file.
pub fn tell_json(v: &Value) -> Option<Told> {
    pose::json(v, false).map(|_| Told { ty: Ty::Motion, ext: "json".into(), bytes: v.to_string().into_bytes() })
}

/// What a file is by its first bytes, as its name's ending.
pub fn sniff(b: &[u8]) -> Option<&'static str> {
    let tag = |at: usize, t: &[u8]| b.len() >= at + t.len() && &b[at..at + t.len()] == t;
    let within = |n: usize, t: &[u8]| b[..b.len().min(n)].windows(t.len()).any(|w| w == t);
    // (the first are what no text begins with)
    Some(match () {
        () if tag(0, b"\x89PNG") => "png",
        () if tag(0, &[0xFF, 0xD8, 0xFF]) => "jpg",
        () if tag(0, b"RIFF") && tag(8, b"WEBP") => "webp",
        () if tag(0, b"RIFF") && tag(8, b"WAVE") => "wav",
        () if tag(0, b"RIFF") && tag(8, b"AVI ") => "avi",
        () if tag(0, b"RIFF") && tag(8, b"RMID") => "mid",
        () if tag(0, b"RF64") && tag(8, b"WAVE") => "wav",
        () if tag(0, b"GIF8") => "gif",
        () if tag(0, b"II*\0") || tag(0, b"MM\0*") => "tif",
        () if tag(0, b"8BPS") => "psd",
        () if tag(0, b"qoif") => "qoi",
        () if tag(0, b"DDS ") => "dds",
        () if tag(0, b"\xABKTX") => "ktx2",
        () if tag(0, b"\0\0\0\x0CJXL ") || tag(0, &[0xFF, 0x0A]) => "jxl",
        () if tag(0, b"\0\0\0\x0CjP  ") => "jp2",
        () if tag(0, b"BM") && b.len() > 26 && u32::from_le_bytes([b[2], b[3], b[4], b[5]]) as usize <= b.len().next_multiple_of(4) && b[14] <= 124 && tag(15, b"\0\0\0") => "bmp",
        () if tag(0, b"\0\0\x01\0") && b.len() > 22 && b[4] > 0 && b[5] == 0 => "ico",
        () if tag(4, b"ftypavif") || tag(4, b"ftypavis") => "avif",
        () if tag(4, b"ftyphe") || tag(4, b"ftypmif1") || tag(4, b"ftypmsf1") => "heic",
        () if tag(4, b"ftypM4A") || tag(4, b"ftypM4B") => "m4a",
        () if tag(4, b"ftyp") => match tracks(b) {
            (false, true) => "m4a",
            _ if tag(8, b"qt  ") => "mov",
            _ => "mp4",
        },
        // (a Matroska file names its tracks' codecs near its start)
        () if tag(0, &[0x1A, 0x45, 0xDF, 0xA3]) => match (within(16384, b"V_"), within(16384, b"A_"), within(64, b"matroska")) {
            (false, true, true) => "mka",
            (false, true, false) => "weba",
            (_, _, true) => "mkv",
            _ => "webm",
        },
        () if tag(0, b"fLaC") => "flac",
        () if tag(0, b"OggS") => {
            if within(80, b"\x80theora") {
                "ogv"
            } else {
                "ogg"
            }
        }
        () if tag(0, b"ID3") => "mp3",
        () if tag(0, b"FORM") && (tag(8, b"AIFF") || tag(8, b"AIFC")) => "aiff",
        () if tag(0, b".snd") => "au",
        () if tag(0, b"caff") => "caf",
        () if tag(0, b"#!AMR") => "amr",
        () if tag(0, &[0x0B, 0x77]) => "ac3",
        () if tag(0, &[0x30, 0x26, 0xB2, 0x75, 0x8E, 0x66, 0xCF, 0x11]) => {
            // (whose stream is a picture's: its type among the head's)
            if within(8192, &[0xC0, 0xEF, 0x19, 0xBC, 0x4D, 0x5B, 0xCF, 0x11]) { "wmv" } else { "wma" }
        }
        () if tag(0, b"FLV\x01") => "flv",
        () if tag(0, b"glTF") => "glb",
        () if tag(0, b"Kaydara FBX") => "fbx",
        () if tag(0, b"ply\n") || tag(0, b"ply\r") => "ply",
        () if tag(0, b"NGSP") => "spz",
        () if tag(0, &[0x1F, 0x8B]) => {
            let mut head = [0u8; 4];
            let read = std::io::Read::read_exact(&mut flate2::read::GzDecoder::new(b), &mut head);
            if read.is_ok() && &head == b"NGSP" { "spz" } else { "gz" }
        }
        () if tag(0, b"PXR-USDC") => "usdc",
        () if tag(0, b"#usda") => "usda",
        () if tag(0, b"MM") && b.len() > 16 && u32::from_le_bytes([b[2], b[3], b[4], b[5]]) as usize == b.len() => "3ds",
        () if b.len() > 84 && u64::from(u32::from_le_bytes([b[80], b[81], b[82], b[83]])) * 50 + 84 == b.len() as u64 => "stl",
        () if tag(0, b"BLENDER") => "blend",
        () if tag(0, b"HIERARCHY") => "bvh",
        () if tag(0, b"Vocaloid Motion Data") => "vmd",
        () if tag(0, b"\x93NUMPY") => "npy",
        () if tag(0, b"MThd") => "mid",
        () if tag(0, b"%PDF") => "pdf",
        () if tag(0, b"%!PS") => "ps",
        () if tag(0, b"PK\x03\x04") => return Some(packed(b)),
        () if tag(0, b"7z\xBC\xAF\x27\x1C") => "7z",
        () if tag(0, b"ISO-10303-21") => "step",
        () if tag(0, b"#?RADIANCE") || tag(0, b"#?RGBE") => "hdr",
        () if tag(0, &[0x76, 0x2F, 0x31, 0x01]) => "exr",
        () if tag(0, b"\0\x01\0\0\0") || tag(0, b"true\0") => "ttf",
        () if tag(0, b"OTTO") => "otf",
        () if tag(0, b"ttcf") => "ttc",
        () if tag(0, b"wOFF") => "woff",
        () if tag(0, b"wOF2") => "woff2",
        () if b.len() > 2 && b[0] == 0xFF && b[1] & 0xF6 == 0xF0 => "aac",
        () if b.len() > 2 && b[0] == 0xFF && b[1] & 0xE6 == 0xE2 && b[2] >> 4 < 15 && b[2] >> 2 & 3 < 3 => "mp3",
        () => return words(b),
    })
}

/// Whether an MP4 has a track of pictures, and one of sound.
fn tracks(b: &[u8]) -> (bool, bool) {
    let mut at = 0usize;
    while let Some(h) = b.get(at..at + 8) {
        let size = match u32::from_be_bytes([h[0], h[1], h[2], h[3]]) {
            0 => b.len() - at,
            1 => b.get(at + 8..at + 16).map_or(0, |v| u64::from_be_bytes([v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]]) as usize),
            n => n as usize,
        };
        let end = at.saturating_add(size).min(b.len());
        if &h[4..] == b"moov" {
            let has = |kind: &[u8]| b[at..end].windows(16).any(|w| w.starts_with(b"hdlr") && &w[12..] == kind);
            return (has(b"vide"), has(b"soun"));
        }
        if size < 8 {
            break;
        }
        at = end;
    }
    (false, false)
}

/// What a ZIP is by the names in it.
fn packed(b: &[u8]) -> &'static str {
    let Ok(list) = zip::list(b) else { return "zip" };
    let has = |f: &dyn Fn(&str) -> bool| list.iter().any(|e| f(&e.name));
    match () {
        () if has(&|n| n == "word/document.xml") => "docx",
        () if has(&|n| n.starts_with("ppt/")) => "pptx",
        () if has(&|n| n.starts_with("xl/")) => "xlsx",
        () if has(&|n| n.starts_with("3D/") && n.ends_with(".model")) => "3mf",
        () if has(&|n| n == "META-INF/container.xml") => "epub",
        () if has(&|n| n == "meta.json") && has(&|n| n.ends_with(".webp")) => "sog",
        () if list.first().is_some_and(|e| [".usdc", ".usda", ".usd"].iter().any(|x| e.name.ends_with(x))) => "usdz",
        () if !list.is_empty() && list.iter().all(|e| e.name.ends_with(".npy")) => "npz",
        () if has(&|n| n.ends_with(".musicxml") || n == "META-INF/container.xml") => "mxl",
        () => "zip",
    }
}

/// What a text is by how it begins.
fn words(b: &[u8]) -> Option<&'static str> {
    let head = String::from_utf8_lossy(&b[..b.len().min(2000)]);
    let head = head.trim_start_matches('\u{feff}').trim_start();
    let low = head.to_ascii_lowercase();
    let line = head.lines().next().unwrap_or_default().trim();
    Some(match () {
        () if b.contains(&0) && !b.starts_with(&[0xFF, 0xFE]) && !b.starts_with(&[0xFE, 0xFF]) => return None,
        () if low.starts_with("<svg") || (low.starts_with("<?xml") && low.contains("<svg")) => "svg",
        () if low.contains("<collada") => "dae",
        () if low.contains("<score-partwise") || low.contains("<score-timewise") => "musicxml",
        () if low.starts_with("<!doctype html") || low.starts_with("<html") => "html",
        () if low.starts_with("<?xml") => "xml",
        () if head.starts_with("; FBX") => "fbx",
        () if head.starts_with("WEBVTT") => "vtt",
        () if low.starts_with("[script info]") => "ass",
        () if line.parse::<u32>().is_ok() && head.lines().nth(1).is_some_and(|l| l.contains(" --> ")) => "srt",
        () if head.starts_with("PathFileType") => "trc",
        () if line == "OFF" || line == "COFF" => "off",
        () if head.starts_with("solid") && head.contains("facet") => "stl",
        () if head.starts_with("0\nSECTION") || head.starts_with("0\r\nSECTION") || head.starts_with("  0\nSECTION") => "dxf",
        () if head.lines().filter(|l| l.starts_with("v ") && l.split_ascii_whitespace().skip(1).filter(|x| x.parse::<f32>().is_ok()).count() >= 3).count() >= 3 => "obj",
        // (a whole one, not a text that begins with a bracket)
        () if head.starts_with(['{', '[']) && serde_json::from_slice::<serde::de::IgnoredAny>(b).is_ok() => {
            if low.contains("\"asset\"") && serde_json::from_slice::<Value>(b).is_ok_and(|v| v["asset"]["version"].is_string()) {
                "gltf"
            } else {
                "json"
            }
        }
        () => return None,
    })
}

/// What a file's name ends with: by its first bytes, by what its address says (`said`), by its type.
pub fn ending_of(b: &[u8], said: Option<String>, mime: &str) -> String {
    let seen = sniff(b);
    let of = mime.split(';').next().unwrap_or_default().trim().to_ascii_lowercase();
    let known = MIMES.iter().find(|(m, _)| *m == of).map(|(_, e)| *e);
    let said = said.filter(|e| !["php", "aspx", "cgi", "ashx", "bin", "dat", "tmp", "octet"].contains(&e.as_str()));
    // (one of the others that begin the same: a zip or a text is what its name says, a sound may be an MP4)
    let same = |seen: &str, e: &str| match seen {
        "zip" | "json" | "xml" | "gz" => !outputs::IMAGE.contains(&e) && outputs::played(std::path::Path::new(&format!("a.{e}"))).is_none(),
        "mp4" => ["m4a", "m4v", "m4b", "mov", "3gp"].contains(&e),
        "m4a" => ["m4b", "aac"].contains(&e),
        "mov" => e == "mp4",
        "ogg" => ["opus", "oga"].contains(&e),
        "webm" => e == "weba",
        "glb" => ["vrm", "vrma"].contains(&e),
        "jpg" => e == "jpeg",
        "tif" => ["tiff", "dng"].contains(&e),
        "usdc" | "usda" => e == "usd",
        "aiff" => ["aif", "aifc"].contains(&e),
        "step" => e == "stp",
        "ico" => e == "cur",
        "usdz" => false,
        "au" => e == "snd",
        "mid" => e == "midi",
        "heic" => e == "heif",
        _ => false,
    };
    match (seen, said, known) {
        (Some(s), Some(e), _) if same(s, &e) => e,
        (Some(s), _, Some(e)) if same(s, e) => e.to_owned(),
        (Some(s), ..) => s.to_owned(),
        (None, Some(e), _) => e,
        (None, None, Some(e)) => e.to_owned(),
        (None, None, None) => {
            let text = std::str::from_utf8(b).is_ok() && !b.contains(&0);
            if text { "txt" } else { "bin" }.to_owned()
        }
    }
}

/// Types whose files' first bytes say too little.
const MIMES: &[(&str, &str)] = &[
    ("text/csv", "csv"),
    ("text/tab-separated-values", "tsv"),
    ("text/vtt", "vtt"),
    ("text/markdown", "md"),
    ("text/x-markdown", "md"),
    ("text/html", "html"),
    ("application/x-subrip", "srt"),
    ("text/srt", "srt"),
    ("application/xml", "xml"),
    ("text/xml", "xml"),
    ("application/vnd.recordare.musicxml+xml", "musicxml"),
    ("application/x-tex", "tex"),
    ("application/yaml", "yaml"),
    ("model/obj", "obj"),
    ("model/stl", "stl"),
    ("model/vnd.collada+xml", "dae"),
    ("model/vnd.usdz+zip", "usdz"),
    ("model/3mf", "3mf"),
    ("model/ply", "ply"),
    ("model/step", "step"),
    ("audio/mpeg", "mp3"),
    ("audio/aac", "aac"),
    ("audio/mp4", "m4a"),
    ("audio/webm", "weba"),
    ("audio/opus", "opus"),
    ("audio/amr", "amr"),
    ("audio/ac3", "ac3"),
    ("audio/x-ms-wma", "wma"),
    ("audio/midi", "mid"),
    ("video/mp2t", "ts"),
    ("video/mpeg", "mpg"),
    ("image/x-tga", "tga"),
    ("image/vnd.adobe.photoshop", "psd"),
];

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn boxed(kind: &[u8], body: &[u8]) -> Vec<u8> {
        [&(body.len() as u32 + 8).to_be_bytes()[..], kind, body].concat()
    }
    /// An MP4's head with tracks of these kinds.
    fn mp4(brand: &[u8], tracks: &[&[u8]]) -> Vec<u8> {
        let hdlr = |k: &&[u8]| boxed(b"hdlr", &[&[0u8; 8][..], *k, &[0; 12]].concat());
        [boxed(b"ftyp", &[brand, &[0; 4]].concat()), boxed(b"mdat", &[7; 40]), boxed(b"moov", &tracks.iter().flat_map(hdlr).collect::<Vec<u8>>())].concat()
    }
    fn zipped(names: &[&str]) -> Vec<u8> {
        zip::write(&names.iter().map(|n| (*n, &b"x"[..])).collect::<Vec<_>>())
    }

    #[test]
    fn told_by_their_first_bytes() {
        let mut stl = vec![b' '; 84 + 50];
        stl[80..84].copy_from_slice(&[1, 0, 0, 0]);
        let webm = |doc: &[u8], codec: &[u8]| [&[0x1A, 0x45, 0xDF, 0xA3, 0x42, 0x82][..], doc, &[0; 20], codec].concat();
        for (b, ext) in [
            (b"\x89PNG\r\n\x1a\n".to_vec(), "png"),
            (b"\xFF\xD8\xFF\xE0".to_vec(), "jpg"),
            (b"RIFF\0\0\0\0WEBPVP8 ".to_vec(), "webp"),
            (b"RIFF\0\0\0\0WAVEfmt ".to_vec(), "wav"),
            (b"\0\0\0\x20ftypavif\0\0\0\0".to_vec(), "avif"),
            (b"\0\0\0\x20ftypheic\0\0\0\0".to_vec(), "heic"),
            (b"\0\0\0\x0CJXL \r\n\x87\n".to_vec(), "jxl"),
            (b"II*\0\x08\0\0\0".to_vec(), "tif"),
            (b"8BPS\0\x01".to_vec(), "psd"),
            (mp4(b"isom", &[b"vide", b"soun"]), "mp4"),
            (mp4(b"isom", &[b"soun"]), "m4a"),
            (mp4(b"qt  ", &[b"vide"]), "mov"),
            (webm(b"webm", b"A_OPUS"), "weba"),
            (webm(b"webm", b"V_VP9 A_OPUS"), "webm"),
            (webm(b"matroska", b"V_MPEG4"), "mkv"),
            (b"OggS\0\x02".to_vec(), "ogg"),
            (b"fLaC\0".to_vec(), "flac"),
            (b"ID3\x04".to_vec(), "mp3"),
            (b"\xFF\xFB\x90\x64".to_vec(), "mp3"),
            (b"\xFF\xF1\x50\x80".to_vec(), "aac"),
            (b"FORM\0\0\0\0AIFFCOMM".to_vec(), "aiff"),
            (b".snd\0\0\0\x18".to_vec(), "au"),
            (b"caff\0\x01".to_vec(), "caf"),
            (b"#!AMR\n".to_vec(), "amr"),
            (b"\x0B\x77\0\0".to_vec(), "ac3"),
            (b"glTF\x02\0\0\0".to_vec(), "glb"),
            (b"Kaydara FBX Binary  \0".to_vec(), "fbx"),
            (b"PXR-USDC\0".to_vec(), "usdc"),
            (stl, "stl"),
            (b"HIERARCHY\nROOT a".to_vec(), "bvh"),
            (b"Vocaloid Motion Data 0002\0".to_vec(), "vmd"),
            (b"MThd\0\0\0\x06".to_vec(), "mid"),
            (b"%PDF-1.7".to_vec(), "pdf"),
            (b"ISO-10303-21;".to_vec(), "step"),
            (zipped(&["[Content_Types].xml", "word/document.xml"]), "docx"),
            (zipped(&["[Content_Types].xml", "xl/workbook.xml"]), "xlsx"),
            (zipped(&["3D/3dmodel.model"]), "3mf"),
            (zipped(&["scene.usdc", "0/a.png"]), "usdz"),
            (zipped(&["poses.npy", "trans.npy"]), "npz"),
            (zipped(&["meta.json", "sh0.webp"]), "sog"),
            (zipped(&["a.png", "b.txt"]), "zip"),
            (b"<?xml version=\"1.0\"?>\n<svg xmlns=\"a\"/>".to_vec(), "svg"),
            (b"<?xml version=\"1.0\"?><COLLADA/>".to_vec(), "dae"),
            (b"<!DOCTYPE html><p>".to_vec(), "html"),
            (b"WEBVTT\n".to_vec(), "vtt"),
            (b"1\n00:00:01,000 --> 00:00:02,000\nHi\n".to_vec(), "srt"),
            (b"v 0 0 0\nv 1 0 0\nv 1 1 0\nf 1 2 3\n".to_vec(), "obj"),
            (br#"{"asset":{"version":"2.0"}}"#.to_vec(), "gltf"),
            (b"[1, 2]".to_vec(), "json"),
        ] {
            assert_eq!(sniff(&b), Some(ext));
        }
        for b in [&b""[..], b"[not json", b"Hello there", b"\0\0\0\0\0\0\0\0", b"BMW is a car maker, not a bitmap."] {
            assert_eq!(sniff(b), None, "{b:?}");
        }
    }

    #[test]
    fn what_a_file_is_taken_for() {
        let t = |b: &[u8], mime: &str, name: &str| {
            let t = tell(b.to_vec(), &Hint { mime, name, ..Hint::default() });
            (t.ty, t.ext)
        };
        let is = |ty: Ty, ext: &str| (ty, ext.to_owned());
        // (its bytes before what was said of it; what they leave open by its name, then its type)
        assert_eq!(t(b"\x89PNG", "image/jpeg", "https://a.b/x.jpg?sig=1.mp3"), is(Ty::Image, "png"));
        assert_eq!(t(b"\0\0\0\x20ftypheic", "", ""), is(Ty::Image, "heic"));
        assert_eq!(t(b"OggS", "audio/opus", ""), is(Ty::Audio, "opus"));
        assert_eq!(t(b"glTF\x02", "", "https://a.b/avatar.vrm"), is(Ty::Mesh, "vrm"));
        assert_eq!(t(b"glTF\x02", "application/octet-stream", "https://a.b/download"), is(Ty::Mesh, "glb"));
        assert_eq!(t(b"PK\x03\x04", "", "scene.usdz"), is(Ty::Mesh, "usdz"));
        assert_eq!(t(b"1,2\n3,4", "text/csv", ""), is(Ty::File, "csv"));
        assert_eq!(t(b"just words", "", ""), is(Ty::File, "txt"));
        assert_eq!(t(&[0, 1, 2, 200], "", "x.php"), is(Ty::File, "bin"));
        assert_eq!(t(b"ply\nformat ascii 1.0\nproperty float f_dc_0\n", "", ""), is(Ty::Splat, "ply"));
        assert_eq!(t(b"ply\nformat ascii 1.0\n", "", ""), is(Ty::Mesh, "ply"));
        assert_eq!(t(b"HIERARCHY\n", "", ""), is(Ty::Motion, "bvh"));
        assert_eq!(t(b"MThd", "", ""), is(Ty::Midi, "mid"));
        assert_eq!(t(&mp4(b"isom", &[b"soun"]), "video/mp4", ""), is(Ty::Audio, "m4a"));
        // raw samples, by their type, by what the format was called; not what only says so
        let raw: Vec<u8> = (0..4800).flat_map(|i| (((i as f32 * 0.05).sin() * 12000.0) as i16).to_le_bytes()).collect();
        for (mime, name, rate) in [("audio/L16;codec=pcm;rate=24000", "", 24000u32), ("application/octet-stream", "pcm_16000", 16000), ("audio/pcm", "", 24000), ("", "ulaw_8000", 8000)] {
            let t = tell(raw.clone(), &Hint { mime, name, ..Hint::default() });
            assert_eq!((t.ty, t.ext.as_str()), (Ty::Audio, "wav"), "{mime} {name}");
            assert_eq!(u32::from_le_bytes(t.bytes[24..28].try_into().unwrap()), rate, "{mime} {name}");
        }
        let said = tell(raw, &Hint { mime: "audio/pcm", rate: Some(44100), channels: Some(2), ..Hint::default() });
        assert_eq!((said.bytes[22], u32::from_le_bytes(said.bytes[24..28].try_into().unwrap())), (2, 44100));
        assert_eq!(t(b"RIFF\0\0\0\0WAVEfmt ", "audio/pcm", "").1, "wav");
        assert_eq!(t(b"ID3\x04aaaa", "audio/mpeg", "pcm_24000"), is(Ty::Audio, "mp3"));
    }

    #[test]
    fn poses_in_an_answer() {
        let v = json!({"people": [{"pose_keypoints_2d": (0..54).map(|i| f64::from(i) + 0.5).collect::<Vec<_>>()}]});
        let t = tell_json(&v).unwrap();
        assert_eq!((t.ty, t.ext.as_str()), (Ty::Motion, "json"));
        assert_eq!(ty_of("json", &t.bytes), Ty::Motion);
        assert!(tell_json(&json!({"text": "hello", "usage": {"tokens": [1, 2, 3]}})).is_none());
        assert_eq!(ty_of("json", b"{\"a\": 1}"), Ty::File);
    }

    /// Whatever comes, something is told of it.
    #[test]
    fn broken_files_are_told_too() {
        let mut dice = fastrand::Rng::with_seed(5);
        let some: Vec<Vec<u8>> = vec![mp4(b"isom", &[b"vide"]), zipped(&["a.npy", "b.npy"]), b"\x1F\x8B\x08\0\0\0\0\0".to_vec(), b"{\"people\": [{\"pose_keypoints_2d\": [1,2,3]}]}".to_vec(), vec![0xFF; 64], vec![0; 200]];
        for k in 0..600 {
            let mut b = some[k % some.len()].clone();
            for _ in 0..k % 4 {
                let at = dice.usize(..b.len());
                b[at] = dice.u8(..);
            }
            b.truncate(dice.usize(..=b.len()));
            for mime in ["", "audio/L16;rate=0", "audio/pcm;rate=99999999999;channels=0", "model/obj"] {
                tell(b.clone(), &Hint { mime, name: "a", rate: Some(0), channels: Some(0) });
            }
        }
    }
}
