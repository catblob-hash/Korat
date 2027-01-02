//! A foreground instance whose lifetime follows stdin. Uses the normal studio and queue.

use crate::args::Args;
use crate::nodes;
use anyhow::{Context, Result};
use axum::{http::header, response::IntoResponse};
use serde_json::json;

/// The version, and the contract with front ends (home.rs says what changed with each).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
pub const API: u32 = 7;

/// `GET /studio/nodes`: the library as it is.
pub fn library(api: bool) -> impl IntoResponse {
    let l = nodes::library(api);
    ([(header::CONTENT_TYPE, "application/json"), (header::CACHE_CONTROL, "no-cache")], l.text.as_str())
}

/// Serves the library until it is stopped, or until who started it is gone (its end of the standard input closes). Says where on the standard
/// output, a line of JSON.
pub async fn serve(a: Args) -> Result<()> {
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", a.port.unwrap_or(0))).await.context("binding a port of this machine")?;
    let inst = crate::Instance { name: "bare".into(), no_engine: true, options: a, ..Default::default() };
    let app = crate::start_runtime(&inst, Default::default(), None, String::new())?;
    let router = crate::studio::router(app);
    println!("{}", json!({"port": listener.local_addr()?.port(), "version": VERSION, "api": API}));
    let gone = tokio::task::spawn_blocking(|| {
        let mut line = String::new();
        while std::io::stdin().read_line(&mut line).is_ok_and(|n| n > 0) {
            line.clear();
        }
    });
    tokio::select! {
        r = axum::serve(listener, router) => r?,
        _ = gone => {}
    }
    Ok(())
}
