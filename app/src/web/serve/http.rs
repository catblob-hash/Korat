//! HTTP/1.1, as much of it as `korat-web` takes: a request with its body read as it is needed, answers from memory or from a file.

use std::fs::File;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::net::TcpStream;
use std::path::Path;

use serde_json::Value;

const MOST_HEAD: usize = 64 << 10;

/// What is left of a request's body.
enum Left {
    Bytes(u64),
    /// (of the chunk at hand; `None`: there is no other)
    Chunks(Option<u64>),
}

pub struct Request<'a> {
    pub method: String,
    pub path: String,
    query: Vec<(String, String)>,
    headers: Vec<(String, String)>,
    from: &'a mut BufReader<TcpStream>,
    left: Left,
}

impl<'a> Request<'a> {
    /// The next one of a connection (`None`: there is no other, or it is none).
    pub fn read(from: &'a mut BufReader<TcpStream>) -> Option<Self> {
        let mut lines = Vec::new();
        let mut all = 0;
        loop {
            let mut l = Vec::new();
            let n = from.by_ref().take(MOST_HEAD as u64).read_until(b'\n', &mut l).ok()?;
            all += n;
            if n == 0 || all > MOST_HEAD {
                return None;
            }
            let l = String::from_utf8_lossy(&l).trim_end().to_owned();
            match (l.is_empty(), lines.is_empty()) {
                (true, true) => {}
                (true, false) => break,
                _ => lines.push(l),
            }
        }
        let mut first = lines[0].split(' ');
        let (method, target) = (first.next()?.to_owned(), first.next()?.to_owned());
        let (path, query) = target.split_once('?').unwrap_or((&target, ""));
        let query = query.split('&').filter(|p| !p.is_empty()).map(|p| p.split_once('=').unwrap_or((p, ""))).map(|(k, v)| (unescaped(k), unescaped(&v.replace('+', "%20")))).collect();
        let headers: Vec<(String, String)> = lines[1..].iter().filter_map(|l| l.split_once(':')).map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_owned())).collect();
        let mut r = Request { method, path: path.to_owned(), query, headers, from, left: Left::Bytes(0) };
        r.left = if r.header("transfer-encoding").is_some_and(|v| v.to_ascii_lowercase().contains("chunked")) { Left::Chunks(Some(0)) } else { Left::Bytes(r.header("content-length").and_then(|v| v.parse().ok()).unwrap_or(0)) };
        if r.header("expect").is_some_and(|v| v.eq_ignore_ascii_case("100-continue")) {
            r.from.get_mut().write_all(b"HTTP/1.1 100 Continue\r\n\r\n").ok()?;
        }
        Some(r)
    }

    pub fn header(&self, k: &str) -> Option<&str> {
        self.headers.iter().find(|(n, _)| n == k).map(|(_, v)| v.as_str())
    }

    pub fn arg(&self, k: &str) -> Option<String> {
        self.query.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone())
    }

    pub fn cookie(&self, k: &str) -> Option<&str> {
        self.header("cookie")?.split(';').filter_map(|c| c.trim().split_once('=')).find(|(n, _)| *n == k).map(|(_, v)| v)
    }

    pub fn closes(&self) -> bool {
        self.header("connection").is_some_and(|c| c.to_ascii_lowercase().contains("close"))
    }

    /// Whether it is no other site's page that asks (a browser says so of every request that a page makes).
    pub fn of_this_site(&self) -> bool {
        self.header("sec-fetch-site").is_none_or(|s| matches!(s, "same-origin" | "none"))
    }

    /// How long its body says it is.
    pub fn length(&self) -> Option<u64> {
        self.header("content-length").and_then(|v| v.parse().ok())
    }

    pub fn reader(&mut self) -> impl Read + '_ {
        Bytes(self)
    }

    /// Its whole body, of `most` bytes at most.
    pub fn body(&mut self, most: u64) -> Result<Vec<u8>, String> {
        let mut out = Vec::new();
        self.reader().take(most + 1).read_to_end(&mut out).map_err(|e| e.to_string())?;
        if out.len() as u64 > most { Err("it is too large".into()) } else { Ok(out) }
    }

    /// Whether all of its body was read (what little is left is, now).
    pub fn done(&mut self) -> bool {
        let _ = std::io::copy(&mut self.reader().take(1 << 20), &mut std::io::sink());
        matches!(self.left, Left::Bytes(0) | Left::Chunks(None))
    }

    fn takes_gzip(&self) -> bool {
        self.header("accept-encoding").is_some_and(|v| v.contains("gzip"))
    }
}

struct Bytes<'r, 'a>(&'r mut Request<'a>);

impl Read for Bytes<'_, '_> {
    fn read(&mut self, to: &mut [u8]) -> std::io::Result<usize> {
        let r = &mut *self.0;
        let line = |from: &mut BufReader<TcpStream>| -> std::io::Result<String> {
            let mut l = String::new();
            from.take(1024).read_line(&mut l)?;
            Ok(l.trim().to_owned())
        };
        let left = match &mut r.left {
            Left::Bytes(n) => n,
            Left::Chunks(None) => return Ok(0),
            Left::Chunks(Some(n)) => {
                if *n == 0 {
                    // (the end of the chunk before leaves an empty line)
                    let mut l = line(r.from)?;
                    if l.is_empty() {
                        l = line(r.from)?;
                    }
                    let size = u64::from_str_radix(l.split(';').next().unwrap_or("").trim(), 16).map_err(|_| std::io::Error::other("a chunk without a size"))?;
                    if size == 0 {
                        line(r.from)?;
                        r.left = Left::Chunks(None);
                        return Ok(0);
                    }
                    *n = size;
                }
                n
            }
        };
        if *left == 0 || to.is_empty() {
            return Ok(0);
        }
        let most = to.len().min(usize::try_from(*left).unwrap_or(usize::MAX));
        let got = r.from.read(&mut to[..most])?;
        if got == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        *left -= got as u64;
        Ok(got)
    }
}

pub enum Body {
    Bytes(Vec<u8>),
    /// A part of a file: from where, how much.
    File(File, u64, u64),
}

pub struct Reply {
    pub status: u16,
    headers: Vec<(&'static str, String)>,
    pub body: Body,
}

fn reason(status: u16) -> &'static str {
    ureq::http::StatusCode::from_u16(status).ok().and_then(|s| s.canonical_reason()).unwrap_or("")
}

/// What a file is, by its ending.
pub fn kind_of(path: &Path) -> &'static str {
    match path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase().as_str() {
        "html" | "htm" => "text/html; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "js" => "text/javascript; charset=utf-8",
        "json" => "application/json; charset=utf-8",
        "wasm" => "application/wasm",
        "txt" | "md" | "csv" | "srt" | "vtt" | "log" => "text/plain; charset=utf-8",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "gif" => "image/gif",
        "avif" => "image/avif",
        "bmp" => "image/bmp",
        "svg" => "image/svg+xml",
        "mp4" | "m4v" => "video/mp4",
        "webm" => "video/webm",
        "mov" => "video/quicktime",
        "mkv" => "video/x-matroska",
        "mp3" => "audio/mpeg",
        "wav" => "audio/wav",
        "flac" => "audio/flac",
        "ogg" | "opus" => "audio/ogg",
        "m4a" => "audio/mp4",
        "pdf" => "application/pdf",
        _ => "application/octet-stream",
    }
}

impl Reply {
    pub fn text(status: u16, kind: &str, body: impl Into<Vec<u8>>) -> Self {
        Reply { status, headers: vec![("content-type", kind.to_owned())], body: Body::Bytes(body.into()) }
    }

    pub fn json(status: u16, v: &Value) -> Self {
        Self::text(status, "application/json; charset=utf-8", v.to_string())
    }

    pub fn header(mut self, k: &'static str, v: String) -> Self {
        self.headers.push((k, v));
        self
    }

    /// A file, or the part of it that is asked for; nothing, when it is the one the browser has.
    pub fn file(path: &Path, r: &Request, cache: &str) -> Self {
        let there = File::open(path).and_then(|f| f.metadata().map(|m| (f, m))).ok().filter(|(_, m)| m.is_file());
        let Some((mut f, meta)) = there else { return Self::json(404, &serde_json::json!({"error": "not there"})) };
        let tag = format!("\"{:x}-{:x}\"", super::watch::time_of(&meta), meta.len());
        let mut headers = vec![("content-type", kind_of(path).to_owned()), ("cache-control", cache.to_owned()), ("etag", tag.clone()), ("x-size", meta.len().to_string()), ("x-time", super::watch::time_of(&meta).to_string())];
        if r.header("if-none-match") == Some(tag.as_str()) {
            return Reply { status: 304, headers, body: Body::Bytes(Vec::new()) };
        }
        let whole = meta.len();
        let range = r.header("range").and_then(|v| v.strip_prefix("bytes=")).and_then(|v| v.split_once('-')).and_then(|(a, b)| match (a.parse::<u64>(), b.parse::<u64>()) {
            (Ok(a), Ok(b)) if a <= b => Some((a, b.min(whole.saturating_sub(1)))),
            (Ok(a), Err(_)) => Some((a, whole.saturating_sub(1))),
            (Err(_), Ok(last)) => Some((whole.saturating_sub(last), whole.saturating_sub(1))),
            _ => None,
        });
        headers.push(("accept-ranges", "bytes".into()));
        if let Some((a, b)) = range {
            if a >= whole {
                headers.push(("content-range", format!("bytes */{whole}")));
                return Reply { status: 416, headers, body: Body::Bytes(Vec::new()) };
            }
            headers.push(("content-range", format!("bytes {a}-{b}/{whole}")));
            return Reply { status: 206, headers, body: Body::File(f, a, b + 1 - a) };
        }
        // (packed beside it: the app is a fifth of its size)
        let packed = path.with_file_name(format!("{}.gz", path.file_name().unwrap_or_default().to_string_lossy()));
        let mut len = whole;
        if r.takes_gzip()
            && let Ok(p) = File::open(&packed)
            && let Ok(m) = p.metadata()
        {
            headers.push(("content-encoding", "gzip".into()));
            headers.push(("vary", "accept-encoding".into()));
            (f, len) = (p, m.len());
        }
        Reply { status: 200, headers, body: Body::File(f, 0, len) }
    }

    /// Writes it. `stays`: the connection goes on after it.
    pub fn write(mut self, r: &Request, to: &mut TcpStream, stays: bool) -> std::io::Result<()> {
        if let Body::Bytes(b) = &mut self.body
            && b.len() > 2048
            && r.takes_gzip()
            && self.headers.iter().any(|(k, v)| *k == "content-type" && (v.starts_with("text/") || v.starts_with("application/json")))
        {
            let mut z = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
            z.write_all(b)?;
            *b = z.finish()?;
            self.headers.push(("content-encoding", "gzip".into()));
        }
        let len = match &self.body {
            Body::Bytes(b) => b.len() as u64,
            Body::File(_, _, n) => *n,
        };
        let mut head = format!("HTTP/1.1 {} {}\r\ncontent-length: {len}\r\n", self.status, reason(self.status));
        for (k, v) in &self.headers {
            head += &format!("{k}: {}\r\n", v.replace(['\r', '\n'], " "));
        }
        if !self.headers.iter().any(|(k, _)| *k == "cache-control") {
            head += "cache-control: no-store\r\n";
        }
        // (shared memory, which the app's threads need, is for pages that let nobody else in)
        head += "cross-origin-opener-policy: same-origin\r\ncross-origin-embedder-policy: require-corp\r\ncross-origin-resource-policy: same-origin\r\nx-content-type-options: nosniff\r\nreferrer-policy: no-referrer\r\n";
        head += if stays { "connection: keep-alive\r\n\r\n" } else { "connection: close\r\n\r\n" };
        to.write_all(head.as_bytes())?;
        if r.method == "HEAD" || self.status == 304 {
            return Ok(());
        }
        match self.body {
            Body::Bytes(b) => to.write_all(&b),
            Body::File(mut f, from, n) => {
                f.seek(SeekFrom::Start(from))?;
                let sent = std::io::copy(&mut f.take(n), to)?;
                // (it got shorter meanwhile: what was promised cannot be kept)
                if sent == n { Ok(()) } else { Err(std::io::ErrorKind::UnexpectedEof.into()) }
            }
        }
    }
}

pub fn unescaped(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        let hex = || u8::from_str_radix(std::str::from_utf8(b.get(i + 1..i + 3)?).ok()?, 16).ok();
        match (b[i], if b[i] == b'%' { hex() } else { None }) {
            (_, Some(x)) => {
                out.push(x);
                i += 3;
            }
            (x, None) => {
                out.push(x);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

pub fn escaped(s: &str) -> String {
    s.bytes().map(|b| if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') { (b as char).to_string() } else { format!("%{b:02X}") }).collect()
}

/// A body in chunks, put together.
pub fn unchunked(mut b: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    while let Some(end) = b.windows(2).position(|w| w == b"\r\n") {
        let size = std::str::from_utf8(&b[..end]).ok().and_then(|s| usize::from_str_radix(s.split(';').next()?.trim(), 16).ok()).unwrap_or(0);
        let Some(piece) = b.get(end + 2..end + 2 + size).filter(|_| size > 0) else { break };
        out.extend_from_slice(piece);
        b = b.get(end + 4 + size..).unwrap_or_default();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn addresses_and_chunks() {
        assert_eq!(unescaped("a%20b%2Fc%E7%8C%AB%zz"), "a b/c猫%zz");
        assert_eq!(unescaped(&escaped("喵 a&b=c?.png")), "喵 a&b=c?.png");
        assert_eq!(unchunked(b"3\r\nabc\r\n2;x=1\r\nde\r\n0\r\n\r\n"), b"abcde");
        assert!(unchunked(b"5\r\nab").is_empty(), "cut off");
    }
}
