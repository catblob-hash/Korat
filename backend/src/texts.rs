//! Texts and tokens as they are: `POST /tokenize`, `/detokenize` (vLLM's forms, and llama.cpp's), and the filling of a gap in a text (`/infill`, llama.cpp's; /v1/completions with `suffix`)
//! for the models trained to do it (Qwen3-Coder-Next, and every Qwen since 2.5 has the tokens for it).

use crate::api::{err, ApiResult};
use crate::openai::{body_json, collect, measure, model_of, now, openai_messages, opts_of, short_id, start, tools_of, words_by, ChatOpts, Raw, Used};
use crate::state::App;
use anyhow::anyhow;
use axum::{
    body::Bytes,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{sse::Event, IntoResponse, Response},
    routing::post,
    Json, Router,
};
use serde_json::{json, Value};
use std::sync::Arc;

pub fn routes() -> Router<Arc<App>> {
    Router::new().route("/tokenize", post(tokenize)).route("/detokenize", post(detokenize)).route("/infill", post(infill))
}

/// What ends a filled gap besides the end of a text: the next token of the format.
pub const ENDS: &[&str] = &["<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>"];

/// A gap in a text, with other files beside it.
#[derive(Default, Debug)]
pub struct Gap {
    pub before: String,
    pub after: String,
    /// (name, text)
    pub files: Vec<(String, String)>,
    /// this one's name
    pub name: String,
}

impl Gap {
    /// As Qwen's coders were trained: the files each behind <|file_sep|>, then the text around the gap.
    pub fn prompt(&self) -> String {
        let mut p = String::new();
        if !self.files.is_empty() {
            p += "<|repo_name|>project\n";
            for (n, t) in &self.files {
                p += &format!("<|file_sep|>{n}\n{t}\n");
            }
            p += &format!("<|file_sep|>{}\n", if self.name.is_empty() { "filename" } else { &self.name });
        }
        p + &format!("<|fim_prefix|>{}<|fim_suffix|>{}<|fim_middle|>", self.before, self.after)
    }
}

async fn tokenize(State(app): State<Arc<App>>, h: HeaderMap, body: Bytes) -> ApiResult<Json<Value>> {
    let b = body_json(&body)?;
    let model = model_of(&h, &b);
    let pieces = |w: &crate::llm::Words, ids: &[u32]| ids.iter().map(|t| w.token(*t).0).collect::<Vec<_>>();
    if b["messages"].is_array() {
        let mut o: ChatOpts = opts_of(&b, &body)?;
        o.tools = tools_of(&body, false, &mut o.asked)?;
        let (b, msgs) = tokio::task::spawn_blocking(move || openai_messages(&b).map(|m| (b, m))).await.map_err(|e| anyhow!("{e}"))??;
        let (ids, n, ctx, w) = measure(&app, model.as_deref(), msgs, o).await?;
        let strs = (b["return_token_strs"] == true).then(|| pieces(&w, &ids));
        // (`measure` has the places of pictures in it, which are one token each here)
        return Ok(Json(json!({"count": n, "max_model_len": ctx, "tokens": ids, "token_strs": strs})));
    }
    let (w, ctx) = words_by(&app, model.as_deref()).await?;
    let bare = |t: &str, add: bool| -> ApiResult<Vec<u32>> { Ok(if add { w.encode(t)? } else { w.tokens(t, &[])?.0 }) };
    if let Some(t) = b["content"].as_str() {
        let ids = bare(t, b["add_special"] == true)?;
        if b["with_pieces"] == true {
            return Ok(Json(json!({"tokens": ids.iter().map(|t| json!({"id": t, "piece": w.token(*t).0})).collect::<Vec<_>>()})));
        }
        return Ok(Json(json!({"tokens": ids})));
    }
    let t = b["prompt"].as_str().ok_or_else(|| err(StatusCode::BAD_REQUEST, "prompt, messages or content: a text is wanted"))?;
    let ids = bare(t, b["add_special_tokens"] != false)?;
    let strs = (b["return_token_strs"] == true).then(|| pieces(&w, &ids));
    Ok(Json(json!({"count": ids.len(), "max_model_len": ctx, "tokens": ids, "token_strs": strs})))
}

async fn detokenize(State(app): State<Arc<App>>, h: HeaderMap, Json(b): Json<Value>) -> ApiResult<Json<Value>> {
    let ids: Option<Vec<u32>> = b["tokens"].as_array().and_then(|a| a.iter().map(|t| t.as_u64().and_then(|t| t.try_into().ok())).collect());
    let ids = ids.ok_or_else(|| err(StatusCode::BAD_REQUEST, "tokens: a list of numbers is required"))?;
    let (w, _) = words_by(&app, model_of(&h, &b).as_deref()).await?;
    let t = String::from_utf8_lossy(&ids.iter().flat_map(|t| w.token(*t).1).collect::<Vec<_>>()).into_owned();
    Ok(Json(json!({"prompt": t, "content": t})))
}

/// {"input_prefix", "input_suffix", "input_extra": [{"filename", "text"}], "prompt": what stands right in front of the gap, "n_predict"}: llama.cpp's answer, {"content", ..}.
async fn infill(State(app): State<Arc<App>>, h: HeaderMap, body: Bytes) -> ApiResult<Response> {
    let b = body_json(&body)?;
    let s = |k: &str| b[k].as_str().unwrap_or("").to_owned();
    let files = b["input_extra"].as_array().map(|a| a.iter().map(|f| (f["filename"].as_str().unwrap_or("tmp").to_owned(), f["text"].as_str().unwrap_or("").to_owned())).collect()).unwrap_or_default();
    let gap = Gap { before: s("input_prefix") + &s("prompt"), after: s("input_suffix"), files, name: s("filename") };
    let mut o = opts_of(&b, &body)?;
    // (one that is not told goes on to the end of its text; llama.cpp's n_predict -1)
    o.max_tokens = o.max_tokens.or(b["n_predict"].as_i64().filter(|n| *n > 0).map(|n| n.min(u32::MAX as i64) as u32)).or(Some(512));
    o.stop.extend(ENDS.iter().map(|s| (*s).to_owned()));
    let mut g = start(&app, model_of(&h, &b).as_deref(), Vec::new(), Some(Raw::Text(gap.prompt())), o).await?;
    let (id, model) = (format!("infill-{}", short_id()), g.model.clone());
    let answer = move |t: String, stop: bool, u: Option<Used>| {
        let mut v = json!({"id": id, "created": now(), "model": model, "index": 0, "content": t, "stop": stop});
        if let Some(u) = u {
            (v["tokens_evaluated"], v["tokens_predicted"], v["tokens_cached"]) = (json!(u.prompt), json!(u.completion), json!(u.cached));
        }
        v
    };
    if b["stream"] != true {
        let all = collect(&mut g, false).await?;
        let u = Used::of(&all);
        let mut v = answer(all[0].content.clone(), true, Some(u));
        v["stop_type"] = json!(if all[0].finish == "length" { "limit" } else { "eos" });
        return Ok(Json(v).into_response());
    }
    Ok(crate::openai::event_stream(
        move |_, p, _| {
            use crate::openai::Piece;
            let v = match p {
                Piece::Content(t) => answer(t, false, None),
                Piece::End { prompt, completion, thought, cached, .. } => {
                    let mut u = Used::default();
                    u.add(prompt, completion, thought, cached);
                    answer(String::new(), true, Some(u))
                }
                Piece::Fail(m) => json!({"error": {"message": m, "code": 500}}),
                _ => return vec![],
            };
            vec![Event::default().data(v.to_string())]
        },
        Vec::new(),
        g,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_gap_as_the_coders_were_trained() {
        let g = Gap { before: "def f(".into(), after: "    return x\n".into(), ..Default::default() };
        assert_eq!(g.prompt(), "<|fim_prefix|>def f(<|fim_suffix|>    return x\n<|fim_middle|>");
        let g = Gap { files: vec![("a.py".into(), "x = 1".into())], name: "b.py".into(), ..g };
        assert_eq!(g.prompt(), "<|repo_name|>project\n<|file_sep|>a.py\nx = 1\n<|file_sep|>b.py\n<|fim_prefix|>def f(<|fim_suffix|>    return x\n<|fim_middle|>");
    }
}
