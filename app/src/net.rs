//! The wire: blocking HTTP(S) to a korat-serve `/v1` API with an optional bearer key, server-sent events read as they
//! come, and HTTP over a Unix socket for the local admin socket. Everything here runs off the UI thread.

use std::io::{BufRead, BufReader, Read};
#[cfg(not(target_family = "wasm"))]
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use serde_json::Value;

/// Where an API is and how to get in.
#[derive(Clone, Debug, PartialEq)]
pub struct Endpoint {
    /// `http(s)://host:port[/prefix]`, no trailing slash, no `/v1`.
    pub base: String,
    pub key: String,
}

/// How a request goes out: from here, with a TLS of our own.
#[cfg(not(target_family = "wasm"))]
fn out(config: ureq::config::Config) -> ureq::Agent {
    config.into()
}

/// In a page the browser would not let it: it goes to `korat-web`, which asks for it (`web::relay`).
#[cfg(target_family = "wasm")]
fn out(config: ureq::config::Config) -> ureq::Agent {
    ureq::Agent::with_parts(config, crate::web::relay::Relay, crate::web::relay::Names)
}

type Settings = ureq::config::ConfigBuilder<ureq::typestate::AgentScope>;

#[cfg(target_family = "wasm")]
fn settings() -> Settings {
    ureq::Agent::config_builder()
}

#[cfg(not(target_family = "wasm"))]
fn settings() -> Settings {
    ureq::Agent::config_builder().tls_config(tls())
}

#[cfg(not(target_family = "wasm"))]
fn tls() -> ureq::tls::TlsConfig {
    static PROVIDER: OnceLock<Arc<rustls::crypto::CryptoProvider>> = OnceLock::new();
    let provider = PROVIDER.get_or_init(|| Arc::new(rustls_graviola::default_provider())).clone();
    ureq::tls::TlsConfig::builder().provider(ureq::tls::TlsProvider::Rustls).unversioned_rustls_crypto_provider(provider).root_certs(ureq::tls::RootCerts::WebPki).build()
}

fn agent(timeout: Option<Duration>) -> ureq::Agent {
    out(settings().http_status_as_error(false).timeout_connect(Some(Duration::from_secs(5))).timeout_global(timeout).build())
}

/// For a service that is not ours: redirects are answers (its key must not go along), `most` is for the whole exchange.
pub fn agent_to(most: Duration) -> ureq::Agent {
    out(settings().http_status_as_error(false).max_redirects(0).max_redirects_will_error(false).timeout_connect(Some(Duration::from_secs(10))).timeout_global(Some(most)).build())
}

/// Names lead to addresses of the world alone, never to this machine or the networks it is in, whatever a name server says of them.
#[cfg(not(target_family = "wasm"))]
#[derive(Debug, Default)]
struct World(ureq::unversioned::resolver::DefaultResolver);

#[cfg(not(target_family = "wasm"))]
impl ureq::unversioned::resolver::Resolver for World {
    fn resolve(&self, uri: &ureq::http::Uri, config: &ureq::config::Config, timeout: ureq::unversioned::transport::NextTimeout) -> Result<ureq::unversioned::resolver::ResolvedSocketAddrs, ureq::Error> {
        let mut some = self.empty();
        self.0.resolve(uri, config, timeout)?.iter().filter(|a| korat_plugin_host::public(a.ip())).for_each(|a| some.push(*a));
        if some.is_empty() { Err(ureq::Error::HostNotFound) } else { Ok(some) }
    }
}

/// The most a plugin gets of one answer.
#[cfg(not(target_family = "wasm"))]
const ANSWER: u64 = 64 << 20;

/// A request of a plugin's (docs/plugins.md). It says who asks as everything of the app's does, and nothing of its user; it is led on to another
/// address only where that lies beneath one the plugin's definition names.
#[cfg(not(target_family = "wasm"))]
pub fn of_plugin(ask: korat_plugin_host::Ask) -> Result<korat_plugin_host::Answer, String> {
    use std::sync::atomic::Ordering;
    let config = settings().http_status_as_error(false).max_redirects(0).max_redirects_will_error(false).timeout_connect(Some(Duration::from_secs(10))).timeout_global(Some(Duration::from_secs(120))).build();
    let agent = ureq::Agent::with_parts(config, ureq::unversioned::transport::DefaultConnector::default(), World::default());
    let who = concat!("korat/", env!("CARGO_PKG_VERSION"));
    let mut url = ask.url.to_owned();
    for _ in 0..5 {
        let reply = match ask.body {
            None => agent.get(&url).header("user-agent", who).call(),
            Some((kind, b)) => agent.post(&url).header("user-agent", who).header("content-type", kind).send(b),
        };
        let reply = reply.map_err(describe)?;
        let status = reply.status().as_u16();
        if let Some(to) = reply.headers().get("location").and_then(|v| v.to_str().ok()).filter(|_| ask.body.is_none() && matches!(status, 301 | 302 | 303 | 307 | 308)) {
            let host = url.splitn(4, '/').take(3).collect::<Vec<_>>().join("/");
            let to = if to.starts_with('/') && !to.starts_with("//") { host + to } else { to.to_owned() };
            if !ask.to.iter().any(|b| korat_plugin_host::beneath(b, &to)) {
                return Err(format!("{url} leads on to {}, which the plugin does not name", to.chars().take(200).collect::<String>()));
            }
            url = to;
            continue;
        }
        let mut body = Vec::new();
        let mut from = reply.into_body().into_with_config().limit(ANSWER + 1).reader();
        let mut part = vec![0u8; 1 << 16];
        loop {
            if ask.stop.load(Ordering::Relaxed) {
                return Err("stopped".into());
            }
            match from.read(&mut part).map_err(|e| e.to_string())? {
                0 => break,
                n => body.extend_from_slice(&part[..n]),
            }
            if body.len() as u64 > ANSWER {
                return Err(format!("an answer of more than {} MB", ANSWER >> 20));
            }
        }
        return Ok(korat_plugin_host::Answer { status, body });
    }
    Err(format!("{} leads on and on", ask.url))
}

/// A backend answers `{"error": {"message": ...}}`, others `{"error": "..."}`.
fn error_of(status: u16, body: &str) -> String {
    let parsed = serde_json::from_str::<Value>(body).ok();
    let message = parsed.as_ref().and_then(|v| v["error"]["message"].as_str().map(str::to_owned).or_else(|| v["error"].as_str().map(str::to_owned)));
    match (status, message) {
        (401, m) => format!("API key 不对或缺少（{}）", m.unwrap_or_default()),
        (_, Some(m)) => crate::i18n::from_backend(&m),
        (_, None) => format!("HTTP {status}: {}", body.chars().take(200).collect::<String>()),
    }
}

pub fn describe(e: ureq::Error) -> String {
    match e {
        ureq::Error::Io(e) => match e.kind() {
            std::io::ErrorKind::ConnectionRefused => "连接被拒绝（服务端没在运行？）".to_owned(),
            std::io::ErrorKind::TimedOut => "连接超时".to_owned(),
            _ => e.to_string(),
        },
        ureq::Error::ConnectionFailed => "连不上".to_owned(),
        ureq::Error::Timeout(_) => "超时".to_owned(),
        other => other.to_string(),
    }
}

fn read(resp: Result<ureq::http::Response<ureq::Body>, ureq::Error>, limit: u64) -> Result<Vec<u8>, String> {
    let mut resp = resp.map_err(describe)?;
    let status = resp.status().as_u16();
    let bytes = resp.body_mut().with_config().limit(limit).read_to_vec().map_err(describe)?;
    if !(200..300).contains(&status) {
        return Err(error_of(status, &String::from_utf8_lossy(&bytes)));
    }
    Ok(bytes)
}

fn json_of(bytes: Vec<u8>) -> Result<Value, String> {
    serde_json::from_slice(&bytes).map_err(|e| format!("回答不是 JSON：{e}"))
}

impl Endpoint {
    fn url(&self, path: &str) -> String {
        format!("{}{path}", self.base)
    }

    fn auth<B>(&self, req: ureq::RequestBuilder<B>) -> ureq::RequestBuilder<B> {
        if self.key.is_empty() { req } else { req.header("authorization", &format!("Bearer {}", self.key)) }
    }

    pub fn get_json(&self, path: &str) -> Result<Value, String> {
        json_of(read(self.auth(agent(Some(Duration::from_secs(20))).get(self.url(path))).call(), 64 << 20)?)
    }

    /// Whether anybody answers there, now.
    pub fn answers(&self) -> bool {
        read(self.auth(agent(Some(Duration::from_secs(5))).get(self.url("/health"))).call(), 1 << 20).is_ok()
    }

    pub fn post_json(&self, path: &str, body: &Value) -> Result<Value, String> {
        json_of(read(self.auth(agent(Some(Duration::from_secs(60))).post(self.url(path))).send_json(body), 64 << 20)?)
    }

    /// POSTs a file's bytes.
    pub fn post_raw(&self, path: &str, body: &[u8]) -> Result<Value, String> {
        json_of(read(self.auth(agent(Some(Duration::from_secs(600))).post(self.url(path))).send(body), 64 << 20)?)
    }

    /// POSTs what is in a file. (In a page its bytes stay on the server.)
    pub fn post_file(&self, path: &str, file: &std::path::Path) -> Result<Value, String> {
        #[cfg(target_family = "wasm")]
        return json_of(crate::web::relay::file(&self.base, path, file)?);
        #[cfg(not(target_family = "wasm"))]
        self.post_raw(path, &std::fs::read(file).map_err(|e| format!("无法读取 {}：{e}", file.display()))?)
    }

    /// GETs `path` as bytes (a picture or a video: up to 4 GiB).
    pub fn get_raw(&self, path: &str) -> Result<Vec<u8>, String> {
        read(self.auth(agent(Some(Duration::from_secs(600))).get(self.url(path))).call(), 4 << 30)
    }

    /// GETs `path` as server-sent events: `on(event, data)` until it returns false or the stream ends.
    pub fn get_sse(&self, path: &str, on: impl FnMut(&str, &str) -> bool) -> Result<(), String> {
        let resp = self.auth(agent(None).get(self.url(path))).header("accept", "text/event-stream").call();
        sse(resp, on)
    }
}

fn sse(resp: Result<ureq::http::Response<ureq::Body>, ureq::Error>, on: impl FnMut(&str, &str) -> bool) -> Result<(), String> {
    let resp = resp.map_err(describe)?;
    let status = resp.status().as_u16();
    if !(200..300).contains(&status) {
        let mut body = String::new();
        let _ = resp.into_body().into_reader().take(1 << 20).read_to_string(&mut body);
        return Err(error_of(status, &body));
    }
    events(BufReader::new(resp.into_body().into_with_config().limit(u64::MAX).reader()), on)
}

/// Reads server-sent events: `on(event, data)` until it returns false or the stream ends.
pub fn events(mut reader: impl BufRead, mut on: impl FnMut(&str, &str) -> bool) -> Result<(), String> {
    let (mut event, mut data) = (String::new(), String::new());
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader.read_line(&mut line).map_err(|e| format!("连接断了：{e}"))?;
        if n == 0 {
            return Ok(());
        }
        let l = line.trim_end_matches(['\r', '\n']);
        if l.is_empty() {
            if !data.is_empty() && !on(&event, &data) {
                return Ok(());
            }
            event.clear();
            data.clear();
        } else if l.starts_with(':') {
            // a keep-alive: lets the caller decide to stop listening
            if !on(":", "") {
                return Ok(());
            }
        } else if let Some(v) = l.strip_prefix("event:") {
            event = v.trim().to_owned();
        } else if let Some(v) = l.strip_prefix("data:") {
            if !data.is_empty() {
                data.push('\n');
            }
            data.push_str(v.strip_prefix(' ').unwrap_or(v));
        }
    }
}

/// A free TCP port on the loopback interface.
pub fn free_port() -> Option<u16> {
    std::net::TcpListener::bind("127.0.0.1:0").ok()?.local_addr().ok().map(|a| a.port())
}

/// A whole (small) body by GET: the release index, say.
pub fn get_bytes(url: &str, limit: u64, timeout: Duration) -> Result<Vec<u8>, String> {
    read(agent(Some(timeout)).get(url).header("User-Agent", concat!("korat/", env!("CARGO_PKG_VERSION"))).call(), limit)
}

/// Downloads `url` into `to` (written beside it first, moved there when whole), telling `progress` (got, total) as it
/// goes; answers the SHA-256 of what came.
pub fn download(url: &str, to: &std::path::Path, mut progress: impl FnMut(u64, u64)) -> Result<String, String> {
    use sha2::{Digest, Sha256};
    use std::io::Write;
    let resp = agent(None).get(url).header("User-Agent", concat!("korat/", env!("CARGO_PKG_VERSION"))).call();
    let mut resp = resp.map_err(describe)?;
    let status = resp.status().as_u16();
    if !(200..300).contains(&status) {
        return Err(format!("HTTP {status}"));
    }
    let total = resp.headers().get("content-length").and_then(|v| v.to_str().ok()).and_then(|v| v.parse().ok()).unwrap_or(0u64);
    let part = to.with_extension("part");
    if let Some(dir) = to.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    let mut f = std::fs::File::create(&part).map_err(|e| format!("{}：{e}", part.display()))?;
    let mut body = resp.body_mut().with_config().limit(u64::MAX).reader();
    let mut buf = vec![0u8; 1 << 18];
    let mut got = 0u64;
    let mut h = Sha256::new();
    loop {
        let n = body.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        f.write_all(&buf[..n]).map_err(|e| e.to_string())?;
        h.update(&buf[..n]);
        got += n as u64;
        progress(got, total);
    }
    drop(f);
    if total > 0 && got != total {
        let _ = std::fs::remove_file(&part);
        return Err(format!("下载不完整（{got} / {total} 字节）"));
    }
    std::fs::rename(&part, to).map_err(|e| e.to_string())?;
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

#[cfg(test)]
mod tests {
    /// A name that leads to this machine, or into the networks it is in, leads a plugin's request nowhere.
    #[test]
    fn a_plugin_s_request_stays_out_of_the_house() {
        use ureq::unversioned::resolver::Resolver;
        let config = ureq::Agent::config_builder().build();
        let timeout = || ureq::unversioned::transport::NextTimeout { after: ureq::unversioned::transport::time::Duration::from_secs(5), reason: ureq::Timeout::Resolve };
        for near in ["https://localhost/x", "https://127.0.0.1/x", "https://[::1]/x", "https://192.168.1.1/x", "https://169.254.169.254/latest/meta-data"] {
            let uri = near.parse().unwrap();
            assert!(super::World::default().resolve(&uri, &config, timeout()).is_err(), "{near}");
        }
        assert_eq!(super::World::default().resolve(&"https://1.1.1.1/x".parse().unwrap(), &config, timeout()).unwrap().len(), 1);
    }
}
