//! `POST /v1/responses`: OpenAI's Responses for the language models, streamed or not. The conversation comes as `input` (a text, or items: messages, calls and their results, reasoning), or
//! goes on from an answer given before (`previous_response_id`: the last ones are kept in memory, unless `store` is false). Functions, formats and the rest as in chat (openai.rs, asked.rs);
//! OpenAI's own tools (web search, files, computers) run on their servers and are refused.

use crate::api::{err, ApiResult};
use crate::openai::{body_json, chat_probs, collect, event_stream, model_of, now, openai_content, opts_of, short_id, start, tools_of, wish_of, ChatMsg, ChatOpts, Piece, Prob, Used, Whole, ROOM};
use crate::state::App;
use crate::tools::Call;
use anyhow::anyhow;
use axum::{
    body::Bytes,
    extract::{Path, State},
    http::{HeaderMap, StatusCode},
    response::{sse::Event, IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde_json::{json, Map, Value};
use std::sync::{Arc, Mutex};

pub fn routes() -> Router<Arc<App>> {
    Router::new().route("/v1/responses", post(create)).route("/v1/responses/{id}", get(read).delete(forget))
}

/// Answers kept: the conversation up to and with them, and the answer as it was given.
struct Kept {
    id: String,
    msgs: Vec<ChatMsg>,
    answer: Value,
}

static KEPT: Mutex<Vec<Kept>> = Mutex::new(Vec::new());
const KEEP: usize = 64;

fn gone(id: &str) -> crate::api::ApiError {
    err(StatusCode::NOT_FOUND, format!("Response with id '{id}' not found (the last {KEEP} are kept, as long as the server runs)."))
}

async fn read(Path(id): Path<String>) -> ApiResult<Json<Value>> {
    KEPT.lock().unwrap().iter().find(|k| k.id == id).map(|k| Json(k.answer.clone())).ok_or_else(|| gone(&id))
}

async fn forget(Path(id): Path<String>) -> ApiResult<Json<Value>> {
    let mut k = KEPT.lock().unwrap();
    let n = k.len();
    k.retain(|k| k.id != id);
    if k.len() == n { Err(gone(&id)) } else { Ok(Json(json!({"id": id, "object": "response", "deleted": true}))) }
}

/// The items of an `input` as a conversation: what an assistant thought, said and called one after the other is one turn.
fn items(input: &Value, out: &mut Vec<ChatMsg>) -> ApiResult<()> {
    let bad = |m: String| err(StatusCode::BAD_REQUEST, m);
    let all = match input {
        Value::String(s) => {
            out.push(ChatMsg { role: "user".into(), text: s.clone(), ..Default::default() });
            return Ok(());
        }
        Value::Array(a) => a,
        _ => return Err(bad("input: a text or a list of items is required".into())),
    };
    let mut room = ROOM;
    // the turn of the assistant's that is being put together
    let mut turn: Option<ChatMsg> = None;
    let mine = || ChatMsg { role: "assistant".into(), ..Default::default() };
    for i in all {
        let kind = i["type"].as_str().unwrap_or("message");
        match kind {
            "message" => {
                let role = i["role"].as_str().unwrap_or("user");
                let mut m = ChatMsg { role: role.to_owned(), ..Default::default() };
                // (an answer's own parts)
                let content = match &i["content"] {
                    Value::Array(a) => Value::Array(a.iter().map(|p| match p["type"].as_str() {
                        Some("output_text") => json!({"type": "text", "text": p["text"]}),
                        Some("refusal") => json!({"type": "text", "text": p["refusal"]}),
                        _ => p.clone(),
                    }).collect()),
                    c => c.clone(),
                };
                openai_content(&content, &mut m, &mut room)?;
                if role == "assistant" {
                    let t = turn.get_or_insert_with(mine);
                    if !t.text.is_empty() && !m.text.is_empty() {
                        t.text += "\n";
                    }
                    t.text += &m.text;
                    continue;
                }
                out.extend(turn.take());
                if m.parts.len() < 2 && !m.seen() {
                    m.parts.clear();
                }
                out.push(m);
            }
            "reasoning" => {
                let text = |k: &str| i[k].as_array().map(|a| a.iter().filter_map(|p| p["text"].as_str()).collect::<Vec<_>>().join("\n")).unwrap_or_default();
                // (a new thought behind a call begins a new turn: the results stand between)
                let t = turn.get_or_insert_with(mine);
                t.reasoning = Some(text("content")).filter(|t| !t.is_empty()).or_else(|| Some(text("summary")).filter(|t| !t.is_empty()));
            }
            "function_call" => {
                let args = match &i["arguments"] {
                    Value::String(s) => s.clone(),
                    v => v.to_string(),
                };
                turn.get_or_insert_with(mine).calls.push(Call::openai(i["call_id"].as_str().or(i["id"].as_str()).unwrap_or(""), i["name"].as_str().unwrap_or(""), &args));
            }
            "function_call_output" => {
                out.extend(turn.take());
                let mut m = ChatMsg { role: "tool".into(), call_id: i["call_id"].as_str().map(str::to_owned), ..Default::default() };
                openai_content(&i["output"], &mut m, &mut room)?;
                if m.parts.len() < 2 && !m.seen() {
                    m.parts.clear();
                }
                out.push(m);
            }
            k => return Err(bad(format!("input items of type {k} are not supported"))),
        }
    }
    out.extend(turn);
    Ok(())
}

/// The answer's items.
fn output(w: &Whole, ids: &Ids, probs: Value) -> Vec<Value> {
    let mut out = Vec::new();
    if !w.reasoning.is_empty() {
        out.push(json!({"id": ids.of("rs", 0), "type": "reasoning", "summary": [], "content": [{"type": "reasoning_text", "text": w.reasoning}], "encrypted_content": null, "status": "completed"}));
    }
    if !w.content.is_empty() || w.calls.is_empty() {
        let status = if w.finish == "length" { "incomplete" } else { "completed" };
        out.push(json!({"id": ids.of("msg", 0), "type": "message", "role": "assistant", "status": status, "content": [{"type": "output_text", "text": w.content, "annotations": [], "logprobs": probs}]}));
    }
    for (i, (id, name, args)) in w.calls.iter().enumerate() {
        out.push(json!({"id": ids.of("fc", i), "type": "function_call", "call_id": id, "name": name, "arguments": args, "status": "completed"}));
    }
    out
}

/// The names of an answer's items.
struct Ids(String);

impl Ids {
    fn of(&self, kind: &str, i: usize) -> String {
        format!("{kind}_{}{i:02}", self.0)
    }
}

/// The probabilities of a text, as this API has them.
fn probs(words: Option<&Arc<crate::llm::Words>>, p: &[Prob]) -> Value {
    if p.is_empty() { json!([]) } else { chat_probs(words, p)["content"].take() }
}

/// The parts of a response that say what was asked.
fn frame(id: &str, model: &str, b: &Value) -> Map<String, Value> {
    let or = |k: &str, d: Value| b.get(k).filter(|v| !v.is_null()).cloned().unwrap_or(d);
    let v = json!({"id": id, "object": "response", "created_at": now(), "model": model, "status": "in_progress", "error": null, "incomplete_details": null, "output": [], "usage": null,
        "instructions": b["instructions"], "max_output_tokens": b["max_output_tokens"], "previous_response_id": b["previous_response_id"], "metadata": or("metadata", json!({})),
        "parallel_tool_calls": or("parallel_tool_calls", json!(true)), "temperature": b["temperature"], "top_p": b["top_p"], "tool_choice": or("tool_choice", json!("auto")),
        "tools": or("tools", json!([])), "text": or("text", json!({"format": {"type": "text"}})), "reasoning": or("reasoning", json!({"effort": null, "summary": null})),
        "store": or("store", json!(true)), "truncation": "disabled", "background": false, "service_tier": "default"});
    if let Value::Object(m) = v { m } else { Map::new() }
}

/// ... with its end.
fn ended(mut f: Map<String, Value>, w: &Whole, out: Vec<Value>, u: Used) -> Value {
    let cut = w.finish == "length";
    f.insert("status".into(), json!(if cut { "incomplete" } else { "completed" }));
    if cut {
        f.insert("incomplete_details".into(), json!({"reason": "max_output_tokens"}));
    } else {
        f.insert("completed_at".into(), json!(now()));
    }
    f.insert("output".into(), Value::Array(out));
    f.insert("usage".into(), json!({"input_tokens": u.prompt, "input_tokens_details": {"cached_tokens": u.cached}, "output_tokens": u.completion, "output_tokens_details": {"reasoning_tokens": u.thought}, "total_tokens": u.prompt + u.completion}));
    Value::Object(f)
}

fn keep(id: &str, mut msgs: Vec<ChatMsg>, w: &Whole, answer: &Value) {
    msgs.push(ChatMsg {
        role: "assistant".into(),
        text: w.content.clone(),
        reasoning: Some(w.reasoning.clone()).filter(|r| !r.is_empty()),
        calls: w.calls.iter().map(|(id, name, args)| Call::openai(id, name, args)).collect(),
        ..Default::default()
    });
    let mut k = KEPT.lock().unwrap();
    k.insert(0, Kept { id: id.to_owned(), msgs, answer: answer.clone() });
    k.truncate(KEEP);
}

async fn create(State(app): State<Arc<App>>, h: HeaderMap, body: Bytes) -> ApiResult<Response> {
    let bad = |m: &str| err(StatusCode::BAD_REQUEST, m);
    let b = body_json(&body)?;
    if b["background"] == true {
        return Err(bad("background: true is not supported"));
    }
    if b.get("conversation").is_some_and(|c| !c.is_null()) {
        return Err(bad("conversation is not supported: previous_response_id goes on from an answer"));
    }
    let mut past = match b["previous_response_id"].as_str() {
        Some(p) => KEPT.lock().unwrap().iter().find(|k| k.id == p).map(|k| k.msgs.clone()).ok_or_else(|| gone(p))?,
        None => Vec::new(),
    };
    // (pictures take their time to decode)
    let (b, said) = tokio::task::spawn_blocking(move || -> ApiResult<_> {
        let mut v = Vec::new();
        items(&b["input"], &mut v)?;
        Ok((b, v))
    })
    .await
    .map_err(|e| anyhow!("{e}"))??;
    past.extend(said);
    if past.is_empty() {
        return Err(bad("input is empty"));
    }
    // (what was told an answer before does not hold for the next one)
    let mut msgs = past.clone();
    if let Some(s) = b["instructions"].as_str().filter(|s| !s.is_empty()) {
        // (a system message comes once and first)
        match msgs.first_mut().filter(|m| matches!(m.role.as_str(), "system" | "developer")) {
            Some(m) => m.text = format!("{s}\n\n{}", m.text),
            None => msgs.insert(0, ChatMsg { role: "system".into(), text: s.to_owned(), ..Default::default() }),
        }
    }
    let mut o = ChatOpts { wish: wish_of(&b)?, ..opts_of(&b, &body)? };
    o.tools = tools_of(&body, false, &mut o.asked)?;
    o.asked.n = 1;
    let list = |k: &str, what: &str| b[k].as_array().is_some_and(|a| a.iter().any(|x| x == what));
    if list("include", "message.output_text.logprobs") || b["top_logprobs"].as_u64().is_some_and(|n| n > 0) {
        o.asked.logprobs = Some(b["top_logprobs"].as_u64().unwrap_or(0).min(20) as u32);
    }
    let mut g = start(&app, model_of(&h, &b).as_deref(), msgs, None, o).await?;
    let stem = short_id();
    let (id, ids) = (format!("resp_{stem}"), Ids(stem));
    let frame = frame(&id, &g.model, &b);
    let store = b["store"] != false;
    let words = g.words.clone();
    if b["stream"] != true {
        let w = collect(&mut g, true).await?.remove(0);
        let out = output(&w, &ids, probs(words.as_ref(), &w.probs));
        let mut u = Used::default();
        u.add(w.prompt, w.completion, w.thought, w.cached);
        let v = ended(frame, &w, out, u);
        if store {
            keep(&id, past, &w, &v);
        }
        return Ok(Json(v).into_response());
    }
    let mut s = Stream { w: Whole::default(), ids, n: 0, open: None, items: Vec::new(), words };
    let first = ["response.created", "response.in_progress"].map(|k| s.ev(k, json!({"response": frame}))).to_vec();
    Ok(event_stream(
        move |_, p, _| {
            let mut out = Vec::new();
            match p {
                Piece::Probs(p) => s.w.probs.extend(p),
                Piece::Prompt(_) => {}
                Piece::Reasoning(t) => {
                    s.to(Open::Thought, &mut out);
                    let (i, id) = s.at();
                    out.push(s.ev("response.reasoning_text.delta", json!({"item_id": id, "output_index": i, "content_index": 0, "delta": t})));
                    s.w.reasoning += &t;
                }
                Piece::Content(t) => {
                    // (without the spaces a reply starts with)
                    let t = if s.w.content.is_empty() { t.trim_start().to_owned() } else { t };
                    if !t.is_empty() {
                        s.to(Open::Text, &mut out);
                        let (i, id) = s.at();
                        out.push(s.ev("response.output_text.delta", json!({"item_id": id, "output_index": i, "content_index": 0, "delta": t, "logprobs": []})));
                        s.w.content += &t;
                    }
                }
                Piece::Call(_, id, name) => {
                    s.w.calls.push((id, name, String::new()));
                    s.to(Open::Call(s.w.calls.len() - 1), &mut out);
                }
                Piece::Args(_, a) => {
                    let (i, id) = s.at();
                    out.push(s.ev("response.function_call_arguments.delta", json!({"item_id": id, "output_index": i, "delta": a})));
                    if let Some(c) = s.w.calls.last_mut() {
                        c.2 += &a;
                    }
                }
                Piece::End { finish, prompt, completion, thought, cached, .. } => {
                    (s.w.finish, s.w.reasoning) = (finish, s.w.reasoning.trim().to_owned());
                    if s.w.content.is_empty() && s.w.calls.is_empty() {
                        s.to(Open::Text, &mut out);
                    }
                    s.shut(&mut out);
                    let mut u = Used::default();
                    u.add(prompt, completion, thought, cached);
                    let v = ended(frame.clone(), &s.w, std::mem::take(&mut s.items), u);
                    if store {
                        keep(&id, std::mem::take(&mut past), &s.w, &v);
                    }
                    out.push(s.ev(if finish == "length" { "response.incomplete" } else { "response.completed" }, json!({"response": v})));
                }
                Piece::Fail(m) => {
                    let mut f = frame.clone();
                    f.insert("status".into(), json!("failed"));
                    f.insert("error".into(), json!({"code": "server_error", "message": m}));
                    out.push(s.ev("response.failed", json!({"response": f})));
                }
            }
            out
        },
        first,
        g,
    ))
}

#[derive(Clone, Copy, PartialEq)]
enum Open {
    Thought,
    Text,
    Call(usize),
}

/// A streamed answer so far.
struct Stream {
    w: Whole,
    ids: Ids,
    /// events so far
    n: u64,
    /// the item that is being written
    open: Option<Open>,
    items: Vec<Value>,
    words: Option<Arc<crate::llm::Words>>,
}

impl Stream {
    fn ev(&mut self, name: &str, mut v: Value) -> Event {
        v["type"] = json!(name);
        v["sequence_number"] = json!(self.n);
        self.n += 1;
        Event::default().event(name).data(v.to_string())
    }

    /// The open item's place and name.
    fn at(&self) -> (usize, String) {
        let id = match self.open {
            Some(Open::Thought) => self.ids.of("rs", 0),
            Some(Open::Call(i)) => self.ids.of("fc", i),
            _ => self.ids.of("msg", 0),
        };
        (self.items.len(), id)
    }

    fn item(&self, done: bool) -> Value {
        let id = self.at().1;
        let status = match (done, self.w.finish) {
            (false, _) => "in_progress",
            (_, "length") => "incomplete",
            _ => "completed",
        };
        match self.open {
            Some(Open::Thought) => json!({"id": id, "type": "reasoning", "summary": [], "encrypted_content": null, "status": status, "content": if done { json!([{"type": "reasoning_text", "text": self.w.reasoning.trim()}]) } else { json!([]) }}),
            Some(Open::Call(i)) => json!({"id": id, "type": "function_call", "call_id": self.w.calls[i].0, "name": self.w.calls[i].1, "arguments": self.w.calls[i].2, "status": status}),
            _ => json!({"id": id, "type": "message", "role": "assistant", "status": status, "content": if done { json!([self.part()]) } else { json!([]) }}),
        }
    }

    fn part(&self) -> Value {
        json!({"type": "output_text", "text": self.w.content, "annotations": [], "logprobs": probs(self.words.as_ref(), &self.w.probs)})
    }

    /// `what` is being written now; what was before is at its end.
    fn to(&mut self, what: Open, out: &mut Vec<Event>) {
        if self.open == Some(what) {
            return;
        }
        self.shut(out);
        self.open = Some(what);
        let (i, id) = self.at();
        let item = self.item(false);
        out.push(self.ev("response.output_item.added", json!({"output_index": i, "item": item})));
        if what == Open::Text {
            out.push(self.ev("response.content_part.added", json!({"item_id": id, "output_index": i, "content_index": 0, "part": {"type": "output_text", "text": "", "annotations": [], "logprobs": []}})));
        }
    }

    fn shut(&mut self, out: &mut Vec<Event>) {
        let Some(o) = self.open else { return };
        let (i, id) = self.at();
        let at = json!({"item_id": id, "output_index": i, "content_index": 0});
        let with = |k: &str, v: Value| {
            let mut a = at.clone();
            a[k] = v;
            a
        };
        match o {
            Open::Thought => out.push(self.ev("response.reasoning_text.done", with("text", json!(self.w.reasoning.trim())))),
            Open::Text => {
                let part = self.part();
                let mut v = with("text", json!(self.w.content));
                v["logprobs"] = part["logprobs"].clone();
                out.push(self.ev("response.output_text.done", v));
                out.push(self.ev("response.content_part.done", with("part", part)));
            }
            Open::Call(k) => {
                let (_, name, args) = self.w.calls[k].clone();
                out.push(self.ev("response.function_call_arguments.done", json!({"item_id": id, "output_index": i, "name": name, "arguments": args})));
            }
        }
        let item = self.item(true);
        out.push(self.ev("response.output_item.done", json!({"output_index": i, "item": item})));
        self.items.push(item);
        self.open = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::Json as Ordered;

    #[test]
    fn items_as_a_conversation() {
        let mut v = Vec::new();
        items(&json!([
            {"role": "developer", "content": "Be brief."},
            {"role": "user", "content": [{"type": "input_text", "text": "Weather?"}]},
            {"type": "reasoning", "summary": [], "content": [{"type": "reasoning_text", "text": "look it up"}]},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "A moment.", "annotations": []}]},
            {"type": "function_call", "call_id": "c1", "name": "get", "arguments": "{\"city\": \"Bonn\"}"},
            {"type": "function_call", "call_id": "c2", "name": "get", "arguments": "{\"city\": \"Kiel\"}"},
            {"type": "function_call_output", "call_id": "c1", "output": "rain"},
            {"type": "function_call_output", "call_id": "c2", "output": [{"type": "input_text", "text": "sun"}]},
            {"role": "user", "content": "And?"}
        ]), &mut v).ok().unwrap();
        assert_eq!(v.iter().map(|m| m.role.as_str()).collect::<Vec<_>>(), ["developer", "user", "assistant", "tool", "tool", "user"]);
        assert_eq!((v[2].text.as_str(), v[2].reasoning.as_deref(), v[2].calls.len()), ("A moment.", Some("look it up"), 2));
        assert_eq!((v[3].text.as_str(), v[4].text.as_str(), v[4].call_id.as_deref()), ("rain", "sun", Some("c2")));
        assert_eq!(v[2].calls[1].json, Ordered::from(&json!({"city": "Kiel"})));
        assert!(items(&json!([{"type": "web_search_call"}]), &mut Vec::new()).is_err());
        assert!(items(&json!(null), &mut Vec::new()).is_err());
    }

    #[test]
    fn an_answer_in_items() {
        let w = Whole { reasoning: "hm".into(), content: "yes".into(), calls: vec![("c".into(), "f".into(), "{}".into())], finish: "tool_calls", prompt: 3, completion: 4, ..Default::default() };
        let out = output(&w, &Ids("x".into()), json!([]));
        assert_eq!(out.iter().map(|i| i["type"].as_str().unwrap()).collect::<Vec<_>>(), ["reasoning", "message", "function_call"]);
        let v = ended(frame("resp_1", "m", &json!({"input": "x"})), &w, out, Used::of(std::slice::from_ref(&w)));
        assert_eq!((v["status"].as_str(), v["usage"]["total_tokens"].as_u64()), (Some("completed"), Some(7)));
        let v = ended(frame("resp_1", "m", &json!({})), &Whole { finish: "length", ..Default::default() }, vec![], Used::default());
        assert_eq!(v["incomplete_details"]["reason"], "max_output_tokens");
    }
}
