//! A ChatGPT subscription is signed in to with the browser on the computer Korat runs on, as Codex does it: not there in a browser's page,
//! where that computer is another one.

pub const CLIENT_VERSION: &str = "";

const NOT_HERE: &str = "网页版不能登录 ChatGPT 账号";

pub fn set_root(_: &std::path::Path) {}

pub fn sign_in(_: &str) -> Result<String, String> {
    Err(NOT_HERE.into())
}

pub fn cancel(_: &str) {}

pub fn sign_out(_: &str) {}

pub fn headers(_: &str) -> Result<Vec<(String, String)>, String> {
    Err(NOT_HERE.into())
}
