//! Requests to other addresses than `korat-web`'s own (the providers of models behind APIs, the instance's backend): a page may not make
//! them, so the server does. The HTTP client is the app's own (`net`); this is what it takes for a connection. A request is handed
//! over whole, with its key, and its answer comes back whole.

use ureq::Error;
use ureq::config::Config;
use ureq::http::Uri;
use ureq::unversioned::resolver::{ResolvedSocketAddrs, Resolver};
use ureq::unversioned::transport::{Buffers, ConnectionDetails, Connector, LazyBuffers, NextTimeout, Transport};

use super::wire;

/// Names are looked up there.
#[derive(Debug)]
pub struct Names;

impl Resolver for Names {
    fn resolve(&self, _: &Uri, _: &Config, _: NextTimeout) -> Result<ResolvedSocketAddrs, Error> {
        let mut all = self.empty();
        all.push(std::net::SocketAddr::from(([0, 0, 0, 0], 0)));
        Ok(all)
    }
}

#[derive(Debug)]
pub struct Relay;

impl Connector<()> for Relay {
    type Out = Line;

    fn connect(&self, details: &ConnectionDetails, _: Option<()>) -> Result<Option<Line>, Error> {
        let c = details.config;
        let site = format!("{}://{}", details.uri.scheme_str().unwrap_or("http"), details.uri.authority().map_or("", |a| a.as_str()));
        Ok(Some(Line { site, sent: Vec::new(), got: None, at: 0, buffers: LazyBuffers::new(c.input_buffer_size(), c.output_buffer_size()) }))
    }
}

/// One request, and its answer.
#[derive(Debug)]
pub struct Line {
    site: String,
    sent: Vec<u8>,
    got: Option<Vec<u8>>,
    at: usize,
    buffers: LazyBuffers,
}

impl Line {
    fn ask(&mut self, wait: NextTimeout) -> Result<Vec<u8>, Error> {
        let most = if wait.after.is_not_happening() { 0 } else { wait.after.as_millis() as u64 };
        let r = wire::ask("POST", "/web/relay", &format!("x-site: {}\nx-most: {most}", self.site), &self.sent);
        let io = |kind, words: &str| Error::Io(std::io::Error::new(kind, words.to_owned()));
        match r.status {
            200 => Ok(r.body),
            0 => Err(io(std::io::ErrorKind::NotConnected, "连不上服务器")),
            status => {
                let words = String::from_utf8_lossy(&r.body).into_owned();
                Err(match wire::header(&r.head, "x-kind") {
                    Some("refused") => io(std::io::ErrorKind::ConnectionRefused, &words),
                    Some("timeout") => Error::Timeout(wait.reason),
                    Some("host") => Error::HostNotFound,
                    Some("connect") => Error::ConnectionFailed,
                    _ if words.is_empty() => io(std::io::ErrorKind::Other, &format!("HTTP {status}")),
                    _ => io(std::io::ErrorKind::Other, &words),
                })
            }
        }
    }
}

impl Transport for Line {
    fn buffers(&mut self) -> &mut dyn Buffers {
        &mut self.buffers
    }

    fn transmit_output(&mut self, amount: usize, _: NextTimeout) -> Result<(), Error> {
        self.sent.extend_from_slice(&self.buffers.output()[..amount]);
        Ok(())
    }

    fn await_input(&mut self, timeout: NextTimeout) -> Result<bool, Error> {
        if self.got.is_none() {
            self.got = Some(self.ask(timeout)?);
        }
        let left = &self.got.as_deref().unwrap_or_default()[self.at..];
        let room = self.buffers.input_append_buf();
        let n = left.len().min(room.len());
        room[..n].copy_from_slice(&left[..n]);
        self.at += n;
        self.buffers.input_appended(n);
        Ok(n > 0)
    }

    /// Each request has a line of its own.
    fn is_open(&mut self) -> bool {
        false
    }

    fn is_tls(&self) -> bool {
        self.site.starts_with("https:")
    }
}

/// Has the server send a file of its own to `site`; the answer.
pub fn file(site: &str, path: &str, file: &std::path::Path) -> Result<Vec<u8>, String> {
    let head = format!("POST {path} HTTP/1.1\r\ncontent-type: application/octet-stream\r\n\r\n");
    let r = wire::ask("POST", &format!("/web/relay?path={}", wire::escaped(&file.to_string_lossy())), &format!("x-site: {site}"), head.as_bytes());
    let at = r.body.windows(4).position(|w| w == b"\r\n\r\n").filter(|_| r.status == 200);
    let Some(at) = at else { return Err(if r.status == 0 { "连不上服务器".into() } else { String::from_utf8_lossy(&r.body).into_owned() }) };
    let well = r.body.get(9..10) == Some(b"2");
    let body = r.body[at + 4..].to_vec();
    if well { Ok(body) } else { Err(String::from_utf8_lossy(&body).chars().take(300).collect()) }
}
