//! Fetching a file: over `https`, checked against its SHA-256 before it has its name, going on where it was after whatever came in between (the
//! line, this program, the machine). What came so far lies beside where the file will, as `<name>.<hash>.part`.

use sha2::{Digest, Sha256};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

/// How long one request goes on: then the next takes over where it was. So a line that says nothing any more holds nothing up for longer.
const EACH: Duration = Duration::from_secs(90);
/// How often it is tried again while nothing at all comes, waiting twice as long each time.
const TRIES: u32 = 6;

#[derive(Debug, PartialEq)]
pub enum Fault {
    Stopped,
    /// Whoever has it wants its reader to sign in, or to agree to something first.
    Gated,
    Said(String),
}

impl<E: std::fmt::Display> From<E> for Fault {
    fn from(e: E) -> Self {
        Fault::Said(e.to_string())
    }
}

type Made<T> = std::result::Result<T, Fault>;

fn agent(timeout: Duration) -> ureq::Agent {
    static PROVIDER: OnceLock<Arc<rustls::crypto::CryptoProvider>> = OnceLock::new();
    let provider = PROVIDER.get_or_init(|| Arc::new(rustls_graviola::default_provider())).clone();
    let tls = ureq::tls::TlsConfig::builder().provider(ureq::tls::TlsProvider::Rustls).unversioned_rustls_crypto_provider(provider).root_certs(ureq::tls::RootCerts::WebPki).build();
    // (where it is led on to is looked at first: `ask`)
    ureq::Agent::config_builder().tls_config(tls).http_status_as_error(false).max_redirects(0).max_redirects_will_error(false).timeout_connect(Some(timeout.min(Duration::from_secs(15)))).timeout_recv_response(Some(timeout.min(Duration::from_secs(30)))).timeout_global(Some(timeout)).build().into()
}

/// Asks for an address from this byte on, led on as often as `goes` lets it.
fn ask(url: &str, from: u64, goes: &dyn Fn(&str) -> bool) -> Made<ureq::http::Response<ureq::Body>> {
    ask_with(url, from, goes, EACH)
}

fn ask_with(url: &str, from: u64, goes: &dyn Fn(&str) -> bool, timeout: Duration) -> Made<ureq::http::Response<ureq::Body>> {
    let agent = agent(timeout);
    let mut url = url.to_owned();
    for _ in 0..8 {
        if !goes(&url) {
            return Err(Fault::Said(format!("not an address files are fetched from: {}", url.chars().take(200).collect::<String>())));
        }
        let mut r = agent.get(&url).header("user-agent", concat!("korat/", env!("CARGO_PKG_VERSION")));
        if from > 0 {
            r = r.header("range", &format!("bytes={from}-"));
        }
        let reply = r.call()?;
        let to = reply.headers().get("location").and_then(|v| v.to_str().ok()).filter(|_| matches!(reply.status().as_u16(), 301 | 302 | 303 | 307 | 308)).map(str::to_owned);
        match to {
            // (to another place on the same host)
            Some(to) if to.starts_with('/') && !to.starts_with("//") => url = url.splitn(4, '/').take(3).collect::<Vec<_>>().join("/") + &to,
            Some(to) => url = to,
            None => return Ok(reply),
        }
    }
    Err(Fault::Said("led on and on".into()))
}

/// Fetch a fresh copy on each host. Partial content never crosses a mirror boundary.
pub fn plugin(url: &str, size: u64, goes: &dyn Fn(&str) -> bool, on: &mut dyn FnMut(u64)->bool) -> Made<Vec<u8>> {
    if !on(0) { return Err(Fault::Stopped); }
    let mut r = ask_with(url, 0, goes, Duration::from_secs(18))?;
    if r.status().as_u16() != 200 { return Err(Fault::Said(format!("HTTP {}", r.status()))); }
    let mut reader = r.body_mut().with_config().limit(size+1).reader();
    let mut bytes = Vec::new();
    let mut chunk = [0u8; 32768];
    loop {
        let n = reader.read(&mut chunk)?;
        if n == 0 { break; }
        if bytes.len() + n > size as usize { return Err(Fault::Said("oversized download".into())); }
        bytes.extend_from_slice(&chunk[..n]);
        if !on(bytes.len() as u64) { return Err(Fault::Stopped); }
    }
    Ok(bytes)
}

/// Registry URLs are fixed endpoints. Never forward the ETag to another host.
pub fn catalogue(url: &str, most: u64, tag: &str) -> Made<Option<(Vec<u8>, String)>> {
    let agent = agent(Duration::from_secs(4));
    let mut request = agent.get(url).header("user-agent", concat!("korat/", env!("CARGO_PKG_VERSION")));
    if !tag.is_empty() {
        request = request.header("if-none-match", tag);
    }
    let mut response = request.call()?;
    match response.status().as_u16() {
        200 => {
            let tag = response.headers().get("etag").and_then(|v| v.to_str().ok()).filter(|s| s.len() <= 256).unwrap_or("").to_owned();
            let bytes = response.body_mut().with_config().limit(most).read_to_vec()?;
            Ok(Some((bytes, tag)))
        }
        304 if !tag.is_empty() => Ok(None),
        status => Err(Fault::Said(format!("HTTP {status}"))),
    }
}

pub fn bytes(url: &str, most: u64, goes: &dyn Fn(&str) -> bool) -> Made<Vec<u8>> {
    let mut r = ask(url, 0, goes)?;
    match r.status().as_u16() {
        200 => Ok(r.body_mut().with_config().limit(most).read_to_vec()?),
        s => Err(Fault::Said(format!("HTTP {s}"))),
    }
}

/// What to fetch.
pub struct Wanted<'a> {
    pub url: &'a str,
    pub to: &'a Path,
    pub bytes: u64,
    pub sha256: &'a str,
    /// Where requests can go.
    pub goes: &'a dyn Fn(&str) -> bool,
}

impl Wanted<'_> {
    /// Where what came so far lies.
    pub fn part(&self) -> PathBuf {
        let name = self.to.file_name().unwrap_or_default().to_string_lossy();
        self.to.with_file_name(format!("{name}.{}.part", &self.sha256[..self.sha256.len().min(8)]))
    }
}

fn hex(h: Sha256) -> String {
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// The hash of what a file has, as long as nobody stops it.
fn hash_of(f: &mut std::fs::File, on: &mut dyn FnMut(u64) -> bool) -> Made<(Sha256, u64)> {
    let (mut h, mut n, mut buf) = (Sha256::new(), 0u64, vec![0u8; 1 << 20]);
    f.seek(SeekFrom::Start(0))?;
    loop {
        if !on(n) {
            return Err(Fault::Stopped);
        }
        match f.read(&mut buf)? {
            0 => return Ok((h, n)),
            k => {
                h.update(&buf[..k]);
                n += k as u64;
            }
        }
    }
}

/// Fetches it. `on` hears how much is there, and says whether to go on. A file of that name that is the one wanted is left as it is; another one is
/// never written over.
pub fn file(w: &Wanted, on: &mut dyn FnMut(u64) -> bool) -> Made<()> {
    let is_it = |on: &mut dyn FnMut(u64) -> bool| -> Made<bool> { Ok(std::fs::metadata(w.to)?.len() == w.bytes && hex(hash_of(&mut std::fs::File::open(w.to)?, on)?.0) == w.sha256) };
    if w.to.exists() {
        return if is_it(on)? { Ok(()) } else { Err(Fault::Said(format!("there is another file {} already", w.to.display()))) };
    }
    if let Some(d) = w.to.parent() {
        std::fs::create_dir_all(d)?;
    }
    let part = w.part();
    let mut f = std::fs::OpenOptions::new().create(true).truncate(false).read(true).write(true).open(&part)?;
    if f.metadata()?.len() > w.bytes {
        f.set_len(0)?;
    }
    let (mut hash, mut have) = hash_of(&mut f, on)?;
    let mut tried = 0;
    while have < w.bytes {
        let before = have;
        let why = match some(w, &mut f, &mut hash, &mut have, on) {
            Ok(()) => continue,
            Err(Fault::Said(why)) => why,
            Err(other) => return Err(other),
        };
        tried = if have > before { 0 } else { tried + 1 };
        if tried >= TRIES {
            return Err(Fault::Said(why));
        }
        // (a moment's rest, in which it can be stopped)
        for _ in 0..(if tried == 0 { 1 } else { 5 << (tried - 1) }) {
            if !on(have) {
                return Err(Fault::Stopped);
            }
            std::thread::sleep(if cfg!(test) { Duration::from_millis(1) } else { Duration::from_millis(100) });
        }
    }
    f.sync_all()?;
    drop(f);
    if hex(hash) != w.sha256 {
        let _ = std::fs::remove_file(&part);
        return Err(Fault::Said("what came is not that file: its SHA-256 is another".into()));
    }
    if w.to.exists() {
        return Err(Fault::Said(format!("there is another file {} already", w.to.display())));
    }
    Ok(std::fs::rename(&part, w.to)?)
}

/// One request's worth of it. (An error once something came is only where the next goes on.)
fn some(w: &Wanted, f: &mut std::fs::File, hash: &mut Sha256, have: &mut u64, on: &mut dyn FnMut(u64) -> bool) -> Made<()> {
    let r = ask(w.url, *have, w.goes)?;
    let status = r.status().as_u16();
    let head = |k: &str| r.headers().get(k).and_then(|v| v.to_str().ok()).unwrap_or("").to_owned();
    let all = match status {
        200 => {
            if *have > 0 {
                // (from the beginning, whatever was asked)
                (*hash, *have) = (Sha256::new(), 0);
                f.set_len(0)?;
            }
            head("content-length").parse().ok()
        }
        206 => {
            let range = head("content-range");
            let (from, all) = range.strip_prefix("bytes ").and_then(|r| r.split_once('/')).ok_or("an answer without its range")?;
            if from.split('-').next().and_then(|n| n.parse().ok()) != Some(*have) {
                return Err(Fault::Said(format!("another part than asked for: {range}")));
            }
            all.parse().ok()
        }
        401 | 403 => return Err(Fault::Gated),
        s => return Err(Fault::Said(format!("HTTP {s}"))),
    };
    if all.is_some_and(|n: u64| n != w.bytes) {
        return Err(Fault::Said(format!("what is there has {} bytes, not {}", all.unwrap_or(0), w.bytes)));
    }
    f.seek(SeekFrom::Start(*have))?;
    let mut body = r.into_body().into_with_config().limit(u64::MAX).reader();
    let mut buf = vec![0u8; 1 << 18];
    loop {
        if !on(*have) {
            return Err(Fault::Stopped);
        }
        let n = body.read(&mut buf)?;
        if n == 0 {
            return if *have == w.bytes { Ok(()) } else { Err(Fault::Said("the connection ended early".into())) };
        }
        if *have + n as u64 > w.bytes {
            return Err(Fault::Said(format!("more than its {} bytes came", w.bytes)));
        }
        f.write_all(&buf[..n])?;
        hash.update(&buf[..n]);
        *have += n as u64;
    }
}

#[cfg(test)]
pub mod served;

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::Ordering::SeqCst;

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("korat-get-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }
    fn body(n: usize) -> Vec<u8> {
        (0..n).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8).collect()
    }
    fn sha(b: &[u8]) -> String {
        korat_plugin_host::id_of(b)
    }

    /// A line that breaks again and again, and a program that ends in the middle: what came is not asked for again.
    #[test]
    fn it_goes_on_where_it_was() {
        let (d, b) = (dir("resume"), body(3_000_000));
        let s = served::start(vec![("/f", 302, "location: /g?x=1\r\n".into(), vec![]), ("/g?x=1", 200, String::new(), b.clone())]);
        let (url, to, h) = (format!("{}/f", s.at), d.join("sub/a.gguf"), sha(&b));
        let goes = |u: &str| u.starts_with(&s.at);
        let w = Wanted { url: &url, to: &to, bytes: b.len() as u64, sha256: &h, goes: &goes };
        s.cut.store(400_000, SeqCst);
        s.cuts.store(3, SeqCst);
        // (it is stopped past the first cuts, as if the program had gone)
        assert_eq!(file(&w, &mut |n| n < 1_500_000), Err(Fault::Stopped));
        let so_far = std::fs::metadata(w.part()).unwrap().len();
        assert!(so_far >= 1_500_000 && so_far < w.bytes && !to.exists(), "{so_far}");
        s.asked.lock().unwrap().clear();
        let mut seen = vec![];
        file(&w, &mut |n| { seen.push(n); true }).unwrap();
        assert!(std::fs::read(&to).unwrap() == b && !w.part().exists());
        let parts: Vec<u64> = s.asked.lock().unwrap().iter().filter(|a| a.0.starts_with("/g")).map(|a| a.1).collect();
        assert_eq!(parts, [so_far]);
        assert!(seen.last() == Some(&w.bytes));
        // (there already: nobody is asked)
        s.asked.lock().unwrap().clear();
        file(&w, &mut |_| true).unwrap();
        assert!(s.asked.lock().unwrap().is_empty());
        // (another file of that name stays)
        std::fs::write(&to, b"mine").unwrap();
        assert!(matches!(file(&w, &mut |_| true), Err(Fault::Said(e)) if e.contains("another file")));
        assert_eq!(std::fs::read(&to).unwrap(), b"mine");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A server that knows no parts begins anew, and what comes then is all of it.
    #[test]
    fn a_server_without_parts_begins_anew() {
        let (d, b) = (dir("whole"), body(900_000));
        let s = served::start(vec![("/f", 200, String::new(), b.clone())]);
        s.whole.store(true, SeqCst);
        s.cut.store(300_000, SeqCst);
        s.cuts.store(2, SeqCst);
        let (url, to, h) = (format!("{}/f", s.at), d.join("a.json"), sha(&b));
        file(&Wanted { url: &url, to: &to, bytes: b.len() as u64, sha256: &h, goes: &|_| true }, &mut |_| true).unwrap();
        assert!(std::fs::read(&to).unwrap() == b);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn what_is_not_the_file_never_has_its_name() {
        let (d, b) = (dir("wrong"), body(500_000));
        let s = served::start(vec![("/f", 200, String::new(), b.clone()), ("/away", 302, "location: https://evil.com/f\r\n".into(), vec![]), ("/round", 302, "location: /round\r\n".into(), vec![]), ("/gated", 401, String::new(), b"sign in".to_vec())]);
        let goes = |u: &str| u.starts_with(&s.at);
        let ask = |path: &str, bytes: usize, h: &str| {
            let (url, to) = (format!("{}{path}", s.at), d.join("a.safetensors"));
            let w = Wanted { url: &url, to: &to, bytes: bytes as u64, sha256: h, goes: &goes };
            let r = file(&w, &mut |_| true).unwrap_err();
            (r, to.exists(), w.part().metadata().map_or(0, |m| m.len()))
        };
        let good = sha(&b);
        let said = |r: &Fault, what: &str| matches!(r, Fault::Said(e) if e.contains(what));
        // (another hash: all of it is let go of, for it is no use to go on with)
        let (r, there, left) = ask("/f", b.len(), &sha(b"x"));
        assert!(said(&r, "SHA-256") && !there && left == 0, "{r:?}");
        let (r, there, _) = ask("/f", b.len() + 1, &good);
        assert!(said(&r, "bytes, not") && !there, "{r:?}");
        let (r, there, _) = ask("/away", b.len(), &good);
        assert!(said(&r, "not an address files are fetched from: https://evil.com/f") && !there, "{r:?}");
        assert!(said(&ask("/round", b.len(), &good).0, "on and on") && said(&ask("/none", b.len(), &good).0, "HTTP 404"));
        assert_eq!(ask("/gated", b.len(), &good).0, Fault::Gated);
        let _ = std::fs::remove_dir_all(&d);
    }
}
