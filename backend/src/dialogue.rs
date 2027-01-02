//! Bind the speech graph a plugin returns. A reference can only name a recording of this request or a take
//! already declared in this speech. The plugin gets text and lengths, no files, samples, raw tokens or engine access.
use crate::plugins::Here;
use crate::prompt::Prompter;
use anyhow::{anyhow, bail, Result};
use drama3::{Request, Split, ROWS};
use korat_plugin_host as host;
use serde::Deserialize;
use serde_json::{json, Value};
use std::time::{Duration, Instant};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Speech {
    takes: Vec<Take>,
    sound: Option<Vec<Part>>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Take {
    prompt: Vec<Part>,
    frames: usize,
    lines: usize,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Part {
    words: Option<Vec<String>>,
    recording: Option<usize>,
    take: Option<usize>,
    from: Option<usize>,
    to: Option<usize>,
    #[serde(default)]
    keep: bool,
}

impl Part {
    fn bind(self, p: &Prompter, recordings: &[usize], prior: usize, prior_rows: usize, prompt: bool) -> Result<(Value, usize)> {
        let (mut v, rows) = match (self.words, self.recording, self.take) {
            (Some(words), None, None) if !words.is_empty() && prompt && self.from.is_none() && self.to.is_none() => {
                // Tokenize literals one at a time. Joining text across a boundary changes the vocabulary merges.
                let mut tokens = Vec::new();
                for w in words {
                    tokens.extend(p.encode(&w)?);
                    if tokens.len() > ROWS { bail!("dialogue prompt exceeds {ROWS} rows"); }
                }
                let n = tokens.len();
                (json!({"tokens": tokens}), n)
            }
            (None, Some(k), None) => {
                let size = *recordings.get(k).ok_or_else(|| anyhow!("no recording {k} in this dialogue"))?;
                let (from, to) = (self.from.unwrap_or(0), self.to.unwrap_or(size));
                if from >= to || to > size { bail!("invalid range of recording {k}"); }
                let mut x = json!({"recording": k});
                if self.from.is_some() { x["from"] = json!(from); }
                if self.to.is_some() { x["to"] = json!(to); }
                (x, to - from)
            }
            (None, None, Some(k)) if k < prior && self.from.is_none() && self.to.is_none() => (json!({"take": k}), prior_rows),
            _ => bail!("expected words, a recording or a preceding take in this dialogue"),
        };
        if self.keep {
            if !prompt { bail!("a sound has no prompt to keep"); }
            v["keep"] = json!(true);
        }
        Ok((v, rows))
    }
}

fn bind(v: Value, p: &Prompter, recordings: &[usize], prior_rows: usize) -> Result<Value> {
    let speech: Speech = serde_json::from_value(v)?;
    if speech.takes.is_empty() || speech.takes.len() > ROWS { bail!("invalid number of dialogue takes"); }
    let mut takes = Vec::new();
    for t in speech.takes {
        if t.frames == 0 || t.lines > ROWS || t.prompt.is_empty() { bail!("invalid dialogue take"); }
        let mut rows = 0usize;
        let mut prompt = Vec::new();
        for part in t.prompt {
            let (x, count) = part.bind(p, recordings, takes.len(), prior_rows, true)?;
            rows = rows.saturating_add(count);
            if rows > ROWS { bail!("the recordings and the text make a prompt of {rows} rows, {ROWS} are the most: shorter recordings, or fewer"); }
            prompt.push(x);
        }
        if rows == 0 { bail!("a dialogue prompt needs at least one row"); }
        takes.push(json!({"prompt": prompt, "frames": t.frames.min(10_200 - rows), "lines": t.lines}));
    }
    let mut job = json!({"takes": takes});
    if let Some(s) = speech.sound {
        if s.is_empty() || s.len() > 3 { bail!("a recording is mended with at most one piece on either side"); }
        job["sound"] = Value::Array(s.into_iter().map(|x| x.bind(p, recordings, takes.len(), 0, false).map(|x| x.0)).collect::<Result<_>>()?);
    }
    Ok(job)
}

fn sandbox(plugin: &crate::plugins::Plugin, function: &str, request: &Request, cancelled: impl Fn() -> bool) -> Result<Value> {
    let options = [("request".to_owned(), json!(serde_json::to_string(request)?))].into_iter().collect();
    let task = host::Task { node: function.to_owned(), calls: vec![host::Call { options, ..Default::default() }], ..Default::default() };
    let loaded = host::Plugin::load(&plugin.bytes, &plugin.id).map_err(anyhow::Error::msg)?;
    let start = Instant::now();
    let mut out = loaded.run(&task, &|| cancelled() || start.elapsed() > Duration::from_secs(30)).map_err(anyhow::Error::msg)?.pop().unwrap_or_default();
    let Some(host::Value::Text(s)) = out.remove("graph").and_then(|mut x| x.pop()) else { bail!("the dialogue plugin returned no graph") };
    Ok(serde_json::from_str(&s)?)
}

pub async fn planned(plugin: Option<&'static Here>, req: Request, p: &Prompter, recordings: &[usize]) -> Result<Value> {
    let ahead = matches!(&req, Request::Speak(a) if a.split == Split::Ahead);
    let graph = if let Some(h) = plugin {
        let plugin = crate::plugins::found().plugins.iter().find(|p| p.id == h.plugin).ok_or_else(|| anyhow!("no such dialogue plugin"))?;
        let alive = std::sync::Arc::new(());
        let gone = std::sync::Arc::downgrade(&alive);
        tokio::task::spawn_blocking(move || sandbox(plugin, &h.function, &req, || gone.strong_count() == 0)).await??
    } else {
        drama3::plan(&req)?
    };
    bind(graph, p, recordings, if ahead { drama3::CHUNK_FRAMES / 3 } else { drama3::CHUNK_FRAMES })
}

#[cfg(test)]
pub fn bound(v: Value, p: &Prompter, recordings: &[usize]) -> Result<Value> {
    bind(v, p, recordings, drama3::CHUNK_FRAMES)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vocabulary() -> Prompter {
        let bpe = br#"{"version":"1.0","model":{"type":"BPE","unk_token":"?","vocab":{"?":0,"a":1,"b":2,"ab":3},"merges":["a b"]}}"#;
        Prompter::from_tokenizer(tokenizers::Tokenizer::from_bytes(bpe).unwrap())
    }

    fn speech(part: Value) -> Value {
        json!({"takes":[{"prompt":[part],"frames":1,"lines":0}]})
    }

    #[test]
    fn words_keep_their_token_boundaries() {
        let p = vocabulary();
        assert_eq!(p.encode("ab").unwrap(), [3]);
        let v = bound(speech(json!({"words":["a","b"],"keep":true})), &p, &[]).unwrap();
        assert_eq!(v["takes"][0]["prompt"][0], json!({"tokens":[1,2],"keep":true}));
    }

    #[test]
    fn references_are_scoped_to_the_request_and_earlier_takes() {
        let p = vocabulary();
        for part in [
            json!({"take":0}), json!({"take":1}), json!({"recording":1}), json!({"recording":0,"to":5}),
            json!({"recording":0,"from":3,"to":3}), json!({"recording":0,"take":0}), json!({"recording":0,"file":"x"}),
            json!({"tokens":[1]}), json!({"words":[]}), json!({"words":[""]}),
        ] {
            assert!(bound(speech(part.clone()), &p, &[4]).is_err(), "{part}");
        }
        let mut v = speech(json!({"recording":0}));
        assert!(bound(v.clone(), &p, &[ROWS + 1]).is_err());
        v["sound"] = json!([{"take":0}]);
        assert!(bound(v.clone(), &p, &[4]).is_ok());
        v["sound"] = json!([{"take":1}]);
        assert!(bound(v, &p, &[4]).is_err());
    }

    #[test]
    #[ignore = "set KORAT_DRAMA_WASM to the built drama-3.wasm"]
    fn wasm_and_native_edit_the_same_recording() {
        let file = std::env::var_os("KORAT_DRAMA_WASM").expect("KORAT_DRAMA_WASM");
        let plugin = crate::plugins::tests::of_file(std::path::Path::new(&file));
        let req = Request::Fill { text: "ab".into(), hints: String::new(), k: 0, frames: 100, from: 18, to: 75, most: None };
        let v = sandbox(&plugin, "plan", &req, || false).unwrap();
        assert_eq!(v, drama3::plan(&req).unwrap());
        assert_eq!(bound(v, &vocabulary(), &[100]).unwrap()["sound"],
            json!([{"recording":0,"from":0,"to":18},{"take":0},{"recording":0,"from":75,"to":100}]));
    }
}
