//! A server of a few files, as the sites are, that hangs up when it is told to: for tests.

use std::io::{BufRead, BufReader, Write};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Mutex};

#[derive(Default)]
pub struct Site {
    pub at: String,
    /// What it answers at a path: the status, a header more, the body.
    pub has: Mutex<Vec<(String, u16, String, Vec<u8>)>>,
    /// It hangs up after this many bytes of a body, this many times.
    pub cut: AtomicU64,
    pub cuts: AtomicUsize,
    /// It has no more than so many bytes of a file yet (0: all).
    pub most: AtomicU64,
    /// It answers from the beginning, whatever part is asked for.
    pub whole: std::sync::atomic::AtomicBool,
    /// The parts asked for.
    pub asked: Mutex<Vec<(String, u64)>>,
}

pub fn start(has: Vec<(&str, u16, String, Vec<u8>)>) -> Arc<Site> {
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let s = Arc::new(Site { at: format!("http://{}", l.local_addr().unwrap()), has: Mutex::new(has.into_iter().map(|(p, s, h, b)| (p.to_owned(), s, h, b)).collect()), ..Site::default() });
    let site = s.clone();
    std::thread::spawn(move || {
        for c in l.incoming().flatten() {
            let site = site.clone();
            std::thread::spawn(move || answer(&site, c));
        }
    });
    s
}

fn answer(s: &Site, mut c: std::net::TcpStream) -> Option<()> {
    let mut lines = BufReader::new(c.try_clone().ok()?).lines().map_while(Result::ok);
    let path = lines.next()?.split(' ').nth(1)?.to_owned();
    let from: u64 = lines.take_while(|l| !l.is_empty()).filter_map(|l| l.to_lowercase().strip_prefix("range: bytes=")?.strip_suffix('-')?.parse().ok()).last().unwrap_or(0);
    s.asked.lock().unwrap().push((path.clone(), from));
    let (status, more, body) = s.has.lock().unwrap().iter().find(|h| h.0 == path).map(|h| (h.1, h.2.clone(), h.3.clone())).unwrap_or((404, String::new(), vec![]));
    let part = status == 200 && from > 0 && !s.whole.load(SeqCst);
    let send = if part { &body[from as usize..] } else { &body[..] };
    let range = if part { format!("content-range: bytes {from}-{}/{}\r\n", body.len() - 1, body.len()) } else { String::new() };
    write!(c, "HTTP/1.1 {} x\r\ncontent-length: {}\r\nconnection: close\r\n{range}{more}\r\n", if part { 206 } else { status }, send.len()).ok()?;
    let cut = s.cuts.load(SeqCst) > 0 && send.len() as u64 > s.cut.load(SeqCst);
    if cut {
        s.cuts.fetch_sub(1, SeqCst);
    }
    let end = if cut { s.cut.load(SeqCst) as usize } else { send.len() };
    let most = match s.most.load(SeqCst) {
        0 => usize::MAX,
        n => n.saturating_sub(from) as usize,
    };
    c.write_all(&send[..end.min(most)]).ok()
}
