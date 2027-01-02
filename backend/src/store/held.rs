//! The models Korat holds (host `source::ACCOUNT`): an index by the hash of the publisher's own file. Whoever names a model, it is looked up here by that; what is not in the index is not to be had, and
//! nothing else is ever fetched. What comes is the model compressed without loss, one file for every kernel library; it lies in its folder as `FILE.korat`, and is the model `FILE` (packed.rs).
//!
//! The one exception is MiniMax H3, whose licence does not let Korat hold it ([`itself`]): the catalogue of this backend says where its publisher has it.

use super::get::{self, Fault};
use korat_plugin_host::source::{self, is_sha256, Held};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

type Held256 = HashMap<String, Held>;

fn account() -> String {
    // (`KORAT_DEV_ACCOUNT`, in a debug build: for tests)
    std::env::var("KORAT_DEV_ACCOUNT").ok().filter(|_| cfg!(debug_assertions)).unwrap_or_else(|| source::ACCOUNT.to_owned())
}

fn read(text: &[u8]) -> Result<Held256, String> {
    let v: Value = serde_json::from_slice(text).map_err(|e| format!("the index of models: {e}"))?;
    if v["schema"] != 1 {
        return Err(format!("the index of models is of form {}, this backend reads 1: update the backend", v["schema"]));
    }
    Ok(v["models"].as_object().into_iter().flatten().filter(|(k, _)| is_sha256(k)).filter_map(|(k, h)| Some((k.clone(), Held::of(h)?))).collect())
}

/// The index, as it was a moment ago or read anew. Empty where there is none yet (Hugging Face says 401 of a project that does not exist).
pub async fn index() -> Result<Arc<Held256>, String> {
    static LAST: tokio::sync::Mutex<Option<(Instant, Arc<Held256>)>> = tokio::sync::Mutex::const_new(None);
    let mut last = LAST.lock().await;
    if let Some((at, i)) = &*last {
        if at.elapsed() < Duration::from_secs(60) {
            return Ok(i.clone());
        }
    }
    let Some(url) = source::index(&account()) else { return Ok(Arc::default()) };
    let get = move || -> Result<Held256, String> {
        let (at, goes) = super::site(&url);
        match get::bytes(&at, 64 << 20, &goes) {
            Ok(b) => read(&b),
            Err(Fault::Gated) => Ok(Held256::new()),
            Err(e) => match super::index::said(e) {
                e if e == "HTTP 401" || e == "HTTP 404" => Ok(Held256::new()),
                e => Err(format!("cannot read the index of models ({url}): {e}")),
            },
        }
    };
    let i = Arc::new(tokio::task::spawn_blocking(get).await.map_err(|e| e.to_string())??);
    *last = Some((Instant::now(), i.clone()));
    Ok(i)
}

/// The files of the catalogue that are fetched from their publisher, by their hashes. (Only this backend's own catalogue is asked: what a plugin or a workflow says of a file has no address.)
fn itself() -> &'static Held256 {
    static ALL: OnceLock<Held256> = OnceLock::new();
    #[cfg(feature = "engine")]
    const CATALOGUE: &str = include_str!("../../nodes/engine/models.json");
    #[cfg(not(feature = "engine"))]
    const CATALOGUE: &str = "[]";
    // (`KORAT_DEV_CATALOGUE`, in a debug build: another one, for tests)
    let dev = std::env::var("KORAT_DEV_CATALOGUE").ok().filter(|_| cfg!(debug_assertions)).and_then(|p| std::fs::read_to_string(p).ok());
    ALL.get_or_init(|| serde_json::from_str::<Vec<Value>>(dev.as_deref().unwrap_or(CATALOGUE)).expect("models.json").iter().filter_map(Held::itself).map(|h| (h.sha256.clone(), h)).collect())
}

/// What there is to fetch for the file with this hash.
pub fn find<'a>(index: &'a Held256, sha256: &str) -> Option<&'a Held> {
    index.get(sha256).or_else(|| itself().get(sha256))
}

/// Where a file is.
pub fn url(h: &Held) -> Result<String, Fault> {
    h.url(&account()).ok_or_else(|| Fault::Said("Korat holds no models yet".into()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn what_is_not_said_whole_is_not_held() {
        let (a, b) = ("a".repeat(64), "b".repeat(64));
        let one = json!({"repo": "x", "file": "m.safetensors.korat", "bytes": 3, "sha256": b, "licence": "MIT"});
        let i = read(json!({"schema": 1, "models": {&a: one, "short": one, &b: {"repo": "x"}}}).to_string().as_bytes()).unwrap();
        assert_eq!(i.keys().collect::<Vec<_>>(), [&a]);
        assert!(read(b"{\"schema\": 2}").unwrap_err().contains("update the backend") && read(b"<html>").is_err());
    }

    /// All of H3 in the catalogue comes from its publisher, as it is, and nothing else does; a copy of Korat's goes before it.
    #[cfg(feature = "engine")]
    #[test]
    fn h3_comes_from_its_publisher() {
        let all: Vec<Value> = serde_json::from_str(include_str!("../../nodes/engine/models.json")).unwrap();
        let mut n = 0;
        for m in &all {
            let (sha, from) = (m["sha256"].as_str().unwrap(), m["from"].as_str().unwrap());
            let h3 = m["licence"].as_str().unwrap().starts_with("MiniMax") || m["name"].as_str().unwrap().contains("minimax_h3");
            let found = find(&Held256::new(), sha).cloned();
            assert_eq!(found.is_some(), h3, "{}", m["name"]);
            let Some(h) = found else { continue };
            assert_eq!((url(&h).ok().as_deref(), h.sha256.as_str(), h.original), (Some(from), sha, true));
            let ours = Held::of(&json!({"repo": "x", "file": "m.safetensors.korat", "bytes": 3, "sha256": "b".repeat(64), "licence": "MIT"})).unwrap();
            assert_eq!(find(&Held256::from([(sha.to_owned(), ours.clone())]), sha), Some(&ours));
            n += 1;
        }
        assert!(n >= 30, "{n}");
        // (an index cannot send anybody elsewhere, nor can a file's address)
        for (repo, file) in [("Somebody/MiniMax-H3", "a.safetensors"), ("Comfy-Org/MiniMax-H3", "../a.safetensors"), ("Comfy-Org/MiniMax-H3", "a.safetensors?x"), ("Comfy-Org/MiniMax-H3", "")] {
            let v = json!({"repo": repo, "file": file, "original": true, "bytes": 3, "sha256": "b".repeat(64), "licence": "MIT"});
            assert!(Held::of(&v).is_none() && Held::itself(&json!({"from": format!("https://huggingface.co/{repo}/resolve/main/{file}"), "bytes": 3, "sha256": "b".repeat(64), "licence": "MIT"})).is_none(), "{v}");
        }
    }
}
