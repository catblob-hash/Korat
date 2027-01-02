//! A stand-in for the channel, for the tests here.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};

use sha2::{Digest, Sha256};

use crate::components::PointerFile;

/// Serves `files` (channel path, like `aisdk/p17/x.json`, to body) from a
/// local server; any other path is a 404. Returns its base URL and the
/// paths asked for, in order.
pub fn serve(files: HashMap<String, Vec<u8>>) -> (String, Arc<Mutex<Vec<String>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind a local port");
    let base = format!("http://{}", listener.local_addr().expect("local address"));
    let asked = Arc::new(Mutex::new(Vec::new()));
    let seen = asked.clone();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let Ok(clone) = stream.try_clone() else { continue };
            let mut reader = BufReader::new(clone);
            let mut request = String::new();
            if reader.read_line(&mut request).is_err() {
                continue;
            }
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).map_or(true, |read| read == 0) || line.trim().is_empty() {
                    break;
                }
            }
            let path = request.split_whitespace().nth(1).unwrap_or("/").trim_start_matches('/').to_owned();
            seen.lock().unwrap().push(path.clone());
            let (status, body) = match files.get(&path) {
                Some(body) => ("200 OK", body.as_slice()),
                None => ("404 Not Found", &b""[..]),
            };
            let head = format!("HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
            let _ = stream.write_all(head.as_bytes());
            let _ = stream.write_all(body);
        }
    });
    (base, asked)
}

pub fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// `bytes` gzipped as the channel publishes them under `<triple>/<gz sha256>/`,
/// with its pointer entry.
pub fn packed(triple: &str, name: &str, bytes: &[u8]) -> (PointerFile, Vec<u8>) {
    let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::best());
    encoder.write_all(bytes).expect("gzip");
    let gz = encoder.finish().expect("gzip");
    let sha = sha256(&gz);
    let file = PointerFile {
        name: name.into(),
        path: format!("{triple}/{sha}/{name}.gz"),
        size: gz.len() as u64,
        sha256: sha,
        unpacked_size: bytes.len() as u64,
        unpacked_sha256: sha256(bytes),
    };
    (file, gz)
}
