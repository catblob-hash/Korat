//! A ChatGPT subscription as a provider: signed in to with the browser as Codex does it (the Agent's code for that), an
//! account per key. Its tokens are in the app's data folder, encrypted with a key in the system's credential store.

use std::path::PathBuf;
use std::sync::OnceLock;

use agent_client::codex_oauth::{CodexOauthConfig, CodexOauthHost, request_headers};

pub use agent_client::codex_oauth::CODEX_MODELS_CLIENT_VERSION as CLIENT_VERSION;

static ROOT: OnceLock<PathBuf> = OnceLock::new();

/// Where the accounts are kept: said once, at start.
pub fn set_root(data_dir: &std::path::Path) {
    let _ = ROOT.set(data_dir.join("chatgpt"));
}

fn host() -> Result<&'static CodexOauthHost, String> {
    static HOST: OnceLock<CodexOauthHost> = OnceLock::new();
    let root = ROOT.get().ok_or("还没登录 ChatGPT")?;
    Ok(HOST.get_or_init(|| CodexOauthHost::new(root.clone(), CodexOauthConfig::default())))
}

/// Signs in: the browser is opened, and this waits until it comes back (or ten minutes). Answers the account's e-mail.
pub fn sign_in(id: &str) -> Result<String, String> {
    let s = host()?.sign_in(id, &|url| {
        crate::jobs::open_url(url);
        Ok(())
    })?;
    s.account.map(|a| a.email.unwrap_or(a.account_id)).ok_or_else(|| "没登录上".into())
}

/// Gives up a sign-in under way.
pub fn cancel(id: &str) {
    if let Ok(h) = host() {
        let _ = h.cancel_sign_in(id);
    }
}

pub fn sign_out(id: &str) {
    if let Ok(h) = host() {
        let _ = h.sign_out(id);
    }
}

/// Where an account's sign-in is kept and its id there, for the Agent's requests (`agent_client::codex_oauth`).
pub fn session(id: &str) -> Option<(&'static CodexOauthHost, String)> {
    host().ok().map(|h| (h, id.to_owned()))
}

/// What a request of an account carries (its token refreshed when it is about to end).
pub fn headers(id: &str) -> Result<Vec<(String, String)>, String> {
    let c = host()?.credentials(id)?;
    let mut h: Vec<(String, String)> = request_headers(&c).into_iter().collect();
    h.push(("authorization".into(), format!("Bearer {}", c.access_token.as_str())));
    Ok(h)
}
