//! Talking to a provider: its list of models, and a conversation with one of them, its answer as it is written. Blocking
//! calls, for a thread of their own. Nothing in the app asks a model anything yet but the trial in the settings; where a
//! provider's models are asked, and with which key, is `crate::media::llm`'s.

use std::io::Read;
use std::sync::Arc;
use std::time::Duration;

use serde_json::{Value, json};

use super::{Format, Model, Provider, is_local, keys};
use crate::net;

/// A part of a conversation.
#[derive(Clone, Debug, Default)]
pub struct Turn {
    /// The model's own words (else the user's).
    pub answer: bool,
    pub text: String,
    /// Pictures before the words: (media type, the file).
    pub images: Vec<(String, Arc<Vec<u8>>)>,
}

impl Turn {
    pub fn user(text: impl Into<String>) -> Turn {
        Turn { text: text.into(), ..Turn::default() }
    }
}

/// What a model is asked.
#[derive(Clone, Debug, Default)]
pub struct Ask {
    pub system: String,
    pub turns: Vec<Turn>,
    /// The most tokens of the answer (None: the service's own, where it has one).
    pub most: Option<u32>,
    pub temperature: Option<f32>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Answer {
    pub text: String,
    /// Tokens read and written, as the service counts them (0: it did not say).
    pub read: u64,
    pub written: u64,
}

/// The most tokens of an answer where the format wants a number.
const MOST: u32 = 8192;

// ---------------------------------------------------------------- the wire

/// The provider's key. Only a local service goes without one.
fn key_of(p: &Provider) -> Result<String, String> {
    let key = match &p.key {
        Some(k) => k.clone(),
        None if p.has_key => keys::get(&p.id)?.unwrap_or_default(),
        None => String::new(),
    };
    if key.is_empty() && !is_local(&p.base) {
        return Err("还没填密钥".into());
    }
    Ok(key)
}

fn headers(format: Format, key: &str) -> Vec<(&'static str, String)> {
    let mut h = vec![("user-agent", concat!("korat/", env!("CARGO_PKG_VERSION")).to_owned())];
    if format == Format::Anthropic {
        h.push(("anthropic-version", "2023-06-01".into()));
    }
    if !key.is_empty() {
        h.push(match format {
            Format::Anthropic => ("x-api-key", key.to_owned()),
            Format::Google | Format::Vertex => ("x-goog-api-key", key.to_owned()),
            Format::Azure => ("api-key", key.to_owned()),
            _ => ("authorization", format!("Bearer {key}")),
        });
    }
    h
}

type Reply = ureq::http::Response<ureq::Body>;

/// A reply that went well, or what is wrong.
fn checked(reply: Result<Reply, ureq::Error>) -> Result<Reply, String> {
    let reply = reply.map_err(|e| match e {
        ureq::Error::Io(e) if e.kind() == std::io::ErrorKind::ConnectionRefused => "连接被拒绝".into(),
        ureq::Error::HostNotFound => "找不到这个主机".into(),
        e => net::describe(e),
    })?;
    let status = reply.status().as_u16();
    if (200..300).contains(&status) {
        return Ok(reply);
    }
    if (300..400).contains(&status) {
        // (not followed: the key would go along)
        let to = reply.headers().get("location").and_then(|l| l.to_str().ok()).unwrap_or("").to_owned();
        return Err(format!("这个地址转到了 {to}：直接填那个地址"));
    }
    let mut body = String::new();
    let _ = reply.into_body().into_reader().take(1 << 16).read_to_string(&mut body);
    let said = serde_json::from_str::<Value>(&body).ok().and_then(|v| said_wrong(&v)).unwrap_or_else(|| body.trim().chars().take(200).collect());
    let what = match status {
        401 | 403 => "密钥不对，或者没有权限".to_owned(),
        404 => "没有这个地址或模型".to_owned(),
        429 => "请求太多，或者额度用完了".to_owned(),
        s => format!("HTTP {s}"),
    };
    Err(if said.is_empty() { what } else { format!("{what}：{said}") })
}

/// The words of an error as services put them.
fn said_wrong(v: &Value) -> Option<String> {
    let v = if v.is_array() { &v[0] } else { v };
    let e = &v["error"];
    e["message"].as_str().or(e.as_str()).or(v["message"].as_str()).or(v["Message"].as_str()).or(v["detail"].as_str()).map(|s| s.trim().to_owned()).filter(|s| !s.is_empty())
}

/// What went wrong, without the key (some services repeat it).
fn hidden(e: String, key: &str) -> String {
    if key.len() < 4 { e } else { e.replace(key, "***") }
}

// ---------------------------------------------------------------- the list of models

/// The models a provider lists.
pub fn models(p: &Provider) -> Result<Vec<Model>, String> {
    let url = p.list_url()?.ok_or("这个服务没有模型列表，手动添加")?;
    models_at(&url, p)
}

/// The models listed at an address of a provider's other than its usual one.
pub fn models_at(url: &str, p: &Provider) -> Result<Vec<Model>, String> {
    let key = key_of(p)?;
    list(url, p.format, &key, &p.headers).map_err(|e| hidden(e, &key))
}

fn list(url: &str, format: Format, key: &str, more: &[(String, String)]) -> Result<Vec<Model>, String> {
    let get = |url: &str, format: Format| {
        let mut req = net::agent_to(Duration::from_secs(30)).get(url).header("accept", "application/json");
        for (k, v) in headers(format, key) {
            req = req.header(k, v);
        }
        for (k, v) in more {
            req = req.header(k.as_str(), v.as_str());
        }
        let mut reply = checked(req.call())?;
        let bytes = reply.body_mut().with_config().limit(32 << 20).read_to_vec().map_err(net::describe)?;
        let v: Value = serde_json::from_slice(&bytes).map_err(|_| "回答的不是模型列表：看看地址对不对".to_owned())?;
        Ok::<_, String>(parse_models(&v))
    };
    let first = get(url, format);
    // (a relay of Anthropic's format often lists its models OpenAI's way)
    if format == Format::Anthropic && !first.as_ref().is_ok_and(|m| !m.is_empty()) {
        let plain = url.split('?').next().unwrap_or(url);
        if let Ok(m) = get(plain, Format::OpenaiChat)
            && !m.is_empty()
        {
            return Ok(m);
        }
    }
    match first {
        Ok(m) if m.is_empty() => Err("列表是空的".into()),
        r => r,
    }
}

/// What an address answers, as JSON (`key`: sent OpenAI's way).
pub fn json_at(url: &str, key: &str) -> Result<Value, String> {
    let get = || {
        let mut req = net::agent_to(Duration::from_secs(30)).get(url).header("accept", "application/json");
        for (k, v) in headers(Format::OpenaiChat, key) {
            req = req.header(k, v);
        }
        let mut reply = checked(req.call())?;
        let bytes = reply.body_mut().with_config().limit(32 << 20).read_to_vec().map_err(net::describe)?;
        serde_json::from_slice(&bytes).map_err(|_| "回答的不是模型列表：看看地址对不对".to_owned())
    };
    get().map_err(|e| hidden(e, key))
}

/// The first of `paths` (dotted) that is a number above 0.
fn count(v: &Value, paths: &[&str]) -> u64 {
    paths.iter().find_map(|p| p.split('.').fold(v, |v, k| &v[k]).as_f64().filter(|n| *n > 0.0)).unwrap_or(0.0) as u64
}

/// Models as any of the services list them: an array under one of a few names (or one inside another), each a name or
/// an object.
fn parse_models(v: &Value) -> Vec<Model> {
    const LISTS: [&str; 6] = ["data", "models", "result", "response", "items", "list"];
    fn rows(v: &Value, deep: bool) -> Option<&Vec<Value>> {
        v.as_array().or_else(|| LISTS.iter().find_map(|k| v[*k].as_array())).or_else(|| if deep { LISTS.iter().find_map(|k| rows(&v[*k], false)) } else { None })
    }
    let mut out: Vec<Model> = Vec::new();
    for r in rows(v, true).into_iter().flatten() {
        let id = r.as_str().or_else(|| ["id", "model", "model_id", "modelId", "slug", "name"].iter().find_map(|k| r[*k].as_str()));
        let Some(id) = id.map(|s| s.trim().strip_prefix("models/").unwrap_or(s.trim())).filter(|s| !s.is_empty()) else { continue };
        if out.iter().any(|m| m.id == id) {
            continue;
        }
        let name = ["display_name", "displayName", "name"].iter().find_map(|k| r[*k].as_str()).map(str::trim).filter(|n| *n != id && !n.starts_with("models/")).unwrap_or("");
        let takes_images = |v: &Value| v.as_array().is_some_and(|a| a.iter().any(|m| m.as_str().is_some_and(|m| m.eq_ignore_ascii_case("image"))));
        let said = [&r["supports_vision"], &r["capabilities"]["vision"], &r["capabilities"]["image_input"]["supported"], &r["capabilities"]["image_input"]].iter().find_map(|v| v.as_bool());
        let vision = said.unwrap_or_else(|| takes_images(&r["input_modalities"]) || takes_images(&r["architecture"]["input_modalities"]) || takes_images(&r["modalities"]["input"]) || sees(id));
        out.push(Model {
            id: id.to_owned(),
            name: name.to_owned(),
            group: String::new(),
            context: count(
                r,
                &[
                    "limit.context",
                    "limits.context",
                    "context_window",
                    "contextWindow",
                    "context_length",
                    "max_context_length",
                    "max_input_tokens",
                    "maxInputTokens",
                    "inputTokenLimit",
                    "max_model_len",
                    "limits.context_window",
                    "capabilities.context_window",
                ],
            ),
            output: count(
                r,
                &["limit.output", "limits.output", "max_output_tokens", "maxOutputTokens", "outputTokenLimit", "max_completion_tokens", "max_tokens", "limits.max_output_tokens", "capabilities.max_output_tokens", "top_provider.max_completion_tokens"],
            ),
            vision,
        });
    }
    out
}

/// Whether a model of this name is known to read pictures.
fn sees(id: &str) -> bool {
    let id = id.to_lowercase();
    let id = id.rsplit('/').next().unwrap_or(&id);
    ["gpt-4o", "gpt-4.1", "gpt-5", "claude-", "gemini-", "vision", "-vl", "pixtral", "llava"].iter().any(|k| id.contains(k)) && !id.contains("embedding")
}

// ---------------------------------------------------------------- a conversation

/// Asks a model of a provider. `on` hears the answer as it comes and says whether to go on; what there is when it does
/// not is the answer.
pub fn ask(p: &Provider, model: &str, ask: &Ask, on: &mut dyn FnMut(&str) -> bool) -> Result<Answer, String> {
    let url = p.ask_url(model)?;
    let key = key_of(p)?;
    talk(&url, p, &key, model, ask, on).map_err(|e| hidden(e, &key))
}

fn talk(url: &str, p: &Provider, key: &str, model: &str, ask: &Ask, on: &mut dyn FnMut(&str) -> bool) -> Result<Answer, String> {
    let mut req = net::agent_to(Duration::from_secs(600)).post(url).header("accept", "text/event-stream, application/json");
    for (k, v) in headers(p.format, key) {
        req = req.header(k, v);
    }
    for (k, v) in &p.headers {
        req = req.header(k.as_str(), v.as_str());
    }
    let mut reply = checked(req.send_json(body(p.format, &p.base, model, ask)))?;
    let mut got = Answer::default();
    let streamed = reply.headers().get("content-type").and_then(|t| t.to_str().ok()).is_some_and(|t| t.contains("event-stream"));
    if !streamed {
        // (Bedrock's, and servers that answer in one piece)
        let bytes = reply.body_mut().with_config().limit(64 << 20).read_to_vec().map_err(net::describe)?;
        let v: Value = serde_json::from_slice(&bytes).map_err(|_| "看不懂回答：看看地址和格式对不对".to_owned())?;
        if !v["error"].is_null() {
            return Err(said_wrong(&v).unwrap_or_else(|| "出错了".into()));
        }
        got.text = whole(&v);
        tally(&v, &mut got);
        on(&got.text);
        return Ok(got);
    }
    let mut wrong = None;
    net::events(std::io::BufReader::new(reply.into_body().into_with_config().limit(u64::MAX).reader()), |_, data| {
        let Ok(v) = serde_json::from_str::<Value>(data) else { return true };
        let failed = matches!(v["type"].as_str(), Some("error" | "response.failed"));
        if failed || !v["error"].is_null() {
            wrong = Some(said_wrong(&v).or_else(|| said_wrong(&v["response"])).unwrap_or_else(|| "出错了".into()));
            return false;
        }
        tally(&v, &mut got);
        let piece = piece(&v);
        got.text.push_str(&piece);
        piece.is_empty() || on(&piece)
    })?;
    match wrong {
        Some(e) => Err(e),
        None => Ok(got),
    }
}

/// The request as each format has it.
fn body(format: Format, base: &str, model: &str, ask: &Ask) -> Value {
    let b64 = |b: &[u8]| base64_simd::STANDARD.encode_to_string(b);
    let data_url = |t: &str, b: &[u8]| format!("data:{t};base64,{}", b64(b));
    // (a turn's pictures, then its words)
    let parts = |t: &Turn, image: &dyn Fn(&str, &[u8]) -> Value, text: &dyn Fn(&str) -> Value| -> Vec<Value> { t.images.iter().map(|(ty, b)| image(ty, b)).chain((!t.text.is_empty()).then(|| text(&t.text))).collect() };
    let role = |t: &Turn, model: &'static str| if t.answer { model } else { "user" };
    let mut v = match format {
        Format::OpenaiResponses | Format::Xai | Format::Azure => {
            let input: Vec<Value> = ask
                .turns
                .iter()
                .map(|t| {
                    let kind = if t.answer { "output_text" } else { "input_text" };
                    json!({"role": role(t, "assistant"), "content": parts(t, &|ty, b| json!({"type": "input_image", "image_url": data_url(ty, b)}), &|s| json!({"type": kind, "text": s}))})
                })
                .collect();
            let mut v = json!({"model": model, "input": input, "stream": true, "store": false});
            if !ask.system.is_empty() {
                v["instructions"] = json!(ask.system);
            }
            if let Some(n) = ask.most {
                v["max_output_tokens"] = json!(n);
            }
            v
        }
        Format::OpenaiChat | Format::OpenaiCompatible => {
            let mut messages = Vec::new();
            if !ask.system.is_empty() {
                messages.push(json!({"role": "system", "content": ask.system}));
            }
            for t in &ask.turns {
                let content = if t.images.is_empty() { json!(t.text) } else { json!(parts(t, &|ty, b| json!({"type": "image_url", "image_url": {"url": data_url(ty, b)}}), &|s| json!({"type": "text", "text": s}))) };
                messages.push(json!({"role": role(t, "assistant"), "content": content}));
            }
            let mut v = json!({"model": model, "messages": messages, "stream": true, "stream_options": {"include_usage": true}});
            if let Some(n) = ask.most {
                // (OpenAI's own newer models refuse the old name, other servers do not know the new one)
                v[if base.contains("api.openai.com") { "max_completion_tokens" } else { "max_tokens" }] = json!(n);
            }
            v
        }
        Format::Anthropic => {
            let messages: Vec<Value> = ask
                .turns
                .iter()
                .map(|t| json!({"role": role(t, "assistant"), "content": parts(t, &|ty, b| json!({"type": "image", "source": {"type": "base64", "media_type": ty, "data": b64(b)}}), &|s| json!({"type": "text", "text": s}))}))
                .collect();
            let mut v = json!({"model": model, "messages": messages, "stream": true, "max_tokens": ask.most.unwrap_or(MOST)});
            if !ask.system.is_empty() {
                v["system"] = json!(ask.system);
            }
            v
        }
        Format::Google | Format::Vertex => {
            let contents: Vec<Value> = ask.turns.iter().map(|t| json!({"role": role(t, "model"), "parts": parts(t, &|ty, b| json!({"inlineData": {"mimeType": ty, "data": b64(b)}}), &|s| json!({"text": s}))})).collect();
            let mut v = json!({"contents": contents});
            if !ask.system.is_empty() {
                v["systemInstruction"] = json!({"parts": [{"text": ask.system}]});
            }
            if let Some(n) = ask.most {
                v["generationConfig"]["maxOutputTokens"] = json!(n);
            }
            if let Some(t) = ask.temperature {
                v["generationConfig"]["temperature"] = json!(t);
            }
            return v;
        }
        Format::Bedrock => {
            let messages: Vec<Value> = ask
                .turns
                .iter()
                .map(|t| {
                    let image = |ty: &str, b: &[u8]| json!({"image": {"format": ty.rsplit('/').next().unwrap_or("png"), "source": {"bytes": b64(b)}}});
                    json!({"role": role(t, "assistant"), "content": parts(t, &image, &|s| json!({"text": s}))})
                })
                .collect();
            let mut v = json!({"messages": messages});
            if !ask.system.is_empty() {
                v["system"] = json!([{"text": ask.system}]);
            }
            if let Some(n) = ask.most {
                v["inferenceConfig"]["maxTokens"] = json!(n);
            }
            if let Some(t) = ask.temperature {
                v["inferenceConfig"]["temperature"] = json!(t);
            }
            return v;
        }
    };
    if let Some(t) = ask.temperature {
        v["temperature"] = json!(t);
    }
    v
}

/// The texts of an array's parts, one after another (thoughts left out).
fn texts(parts: &Value) -> String {
    parts.as_array().into_iter().flatten().filter(|p| p["thought"].as_bool() != Some(true)).filter_map(|p| p["text"].as_str()).collect()
}

/// The words an event of the stream adds.
fn piece(v: &Value) -> String {
    if let Some(s) = v["choices"][0]["delta"]["content"].as_str() {
        return s.to_owned();
    }
    match v["type"].as_str() {
        Some("response.output_text.delta") => v["delta"].as_str().unwrap_or("").to_owned(),
        Some("content_block_delta") => v["delta"]["text"].as_str().unwrap_or("").to_owned(),
        _ => texts(&v["candidates"][0]["content"]["parts"]),
    }
}

/// The words of an answer in one piece.
fn whole(v: &Value) -> String {
    if let Some(s) = v["choices"][0]["message"]["content"].as_str() {
        return s.to_owned();
    }
    let responses: String = v["output"].as_array().into_iter().flatten().map(|o| texts(&o["content"])).collect();
    [responses, texts(&v["content"]), texts(&v["output"]["message"]["content"]), texts(&v["candidates"][0]["content"]["parts"])].concat()
}

/// The tokens counted, wherever the format says them (a later count is the whole one).
fn tally(v: &Value, got: &mut Answer) {
    let said = [&v["usage"], &v["response"]["usage"], &v["message"]["usage"], &v["usageMetadata"]];
    for u in said {
        let (read, written) = (count(u, &["prompt_tokens", "input_tokens", "inputTokens", "promptTokenCount"]), count(u, &["completion_tokens", "output_tokens", "outputTokens", "candidatesTokenCount"]));
        if read > 0 {
            got.read = read;
        }
        if written > 0 {
            got.written = written;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;

    use super::*;

    /// A server of one connection after another: answers each request with the next of `answers` (status line and
    /// headers, body) and gives back what it was asked (request line, headers lower case, body).
    fn serve(answers: Vec<(&'static str, String)>) -> (String, std::thread::JoinHandle<Vec<(String, Vec<String>, Value)>>) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}/v1", l.local_addr().unwrap());
        let t = std::thread::spawn(move || {
            let mut asked = Vec::new();
            for (head, answer) in answers {
                let (s, _) = l.accept().unwrap();
                let mut r = BufReader::new(s);
                let mut line = String::new();
                r.read_line(&mut line).unwrap();
                let (mut headers, mut len) = (Vec::new(), 0);
                loop {
                    let mut h = String::new();
                    r.read_line(&mut h).unwrap();
                    let h = h.trim().to_lowercase();
                    if h.is_empty() {
                        break;
                    }
                    if let Some(n) = h.strip_prefix("content-length:") {
                        len = n.trim().parse().unwrap();
                    }
                    headers.push(h);
                }
                let mut b = vec![0; len];
                r.read_exact(&mut b).unwrap();
                asked.push((line.trim().to_owned(), headers, serde_json::from_slice(&b).unwrap_or(Value::Null)));
                let mut s = r.into_inner();
                write!(s, "HTTP/1.1 {head}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{answer}", answer.len()).unwrap();
            }
            asked
        });
        (base, t)
    }

    const JSON: &str = "200 OK\r\ncontent-type: application/json";
    const SSE: &str = "200 OK\r\ncontent-type: text/event-stream";

    /// A provider with a key in (the tests') store.
    fn provider(format: Format, base: &str) -> Provider {
        let id = format!("{:016x}", fastrand::u64(..));
        keys::set(&id, "sk-test-123456").unwrap();
        Provider { id, format, base: base.into(), has_key: true, ..Provider::default() }
    }

    fn events(data: &[Value]) -> String {
        data.iter().map(|v| format!("data: {v}\n\n")).chain(["data: [DONE]\n\n".to_owned()]).collect()
    }

    #[test]
    fn each_format_is_asked_and_heard_its_own_way() {
        let cases = [
            (
                Format::OpenaiChat,
                events(&[
                    json!({"choices": [{"delta": {"role": "assistant"}}]}),
                    json!({"choices": [{"delta": {"content": "Hel"}}]}),
                    json!({"choices": [{"delta": {"content": "lo"}}]}),
                    json!({"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 2}}),
                ]),
                "POST /v1/chat/completions HTTP/1.1",
                "authorization: bearer sk-test-123456",
            ),
            (
                Format::OpenaiResponses,
                events(&[
                    json!({"type": "response.output_text.delta", "delta": "Hel"}),
                    json!({"type": "response.output_text.delta", "delta": "lo"}),
                    json!({"type": "response.completed", "response": {"usage": {"input_tokens": 7, "output_tokens": 2}}}),
                ]),
                "POST /v1/responses HTTP/1.1",
                "authorization: bearer sk-test-123456",
            ),
            (
                Format::Anthropic,
                events(&[
                    json!({"type": "message_start", "message": {"usage": {"input_tokens": 7, "output_tokens": 1}}}),
                    json!({"type": "content_block_delta", "delta": {"type": "thinking_delta", "thinking": "hm"}}),
                    json!({"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Hello"}}),
                    json!({"type": "message_delta", "delta": {}, "usage": {"output_tokens": 2}}),
                ]),
                "POST /v1/messages HTTP/1.1",
                "x-api-key: sk-test-123456",
            ),
            (
                Format::Google,
                events(&[
                    json!({"candidates": [{"content": {"parts": [{"text": "hm", "thought": true}, {"text": "Hel"}]}}]}),
                    json!({"candidates": [{"content": {"parts": [{"text": "lo"}]}}], "usageMetadata": {"promptTokenCount": 7, "candidatesTokenCount": 2}}),
                ]),
                "POST /v1/models/m:streamGenerateContent?alt=sse HTTP/1.1",
                "x-goog-api-key: sk-test-123456",
            ),
        ];
        for (format, stream, line, auth) in cases {
            let (base, t) = serve(vec![(SSE, stream)]);
            let a = Ask { system: "sys".into(), turns: vec![Turn { images: vec![("image/png".into(), Arc::new(vec![1, 2, 3]))], ..Turn::user("hi") }], most: Some(9), temperature: Some(0.5) };
            let mut heard = String::new();
            let got = ask(&provider(format, &base), "m", &a, &mut |s| {
                heard.push_str(s);
                true
            })
            .unwrap();
            assert_eq!((got, heard.as_str()), (Answer { text: "Hello".into(), read: 7, written: 2 }, "Hello"), "{format:?}");
            let asked = t.join().unwrap();
            assert_eq!(asked[0].0, line);
            assert!(asked[0].1.iter().any(|h| h == auth), "{format:?}: {:?}", asked[0].1);
            let sent = asked[0].2.to_string();
            assert!(sent.contains("AQID") && sent.contains("sys") && sent.contains("hi"), "{sent}");
        }
    }

    #[test]
    fn an_answer_in_one_piece_is_read_too() {
        for (format, v) in [
            (Format::Bedrock, json!({"output": {"message": {"content": [{"text": "Hello"}]}}, "usage": {"inputTokens": 7, "outputTokens": 2}})),
            (Format::OpenaiCompatible, json!({"choices": [{"message": {"content": "Hello"}}], "usage": {"prompt_tokens": 7, "completion_tokens": 2}})),
            (Format::Xai, json!({"output": [{"type": "reasoning"}, {"type": "message", "content": [{"type": "output_text", "text": "Hello"}]}], "usage": {"input_tokens": 7, "output_tokens": 2}})),
        ] {
            let (base, t) = serve(vec![(JSON, v.to_string())]);
            let got = ask(&provider(format, &base), "a:b", &Ask { turns: vec![Turn::user("hi")], ..Ask::default() }, &mut |_| true).unwrap();
            assert_eq!(got, Answer { text: "Hello".into(), read: 7, written: 2 }, "{format:?}");
            let asked = t.join().unwrap();
            if format == Format::Bedrock {
                assert_eq!(asked[0].0, "POST /v1/model/a%3Ab/converse HTTP/1.1");
            }
        }
    }

    #[test]
    fn what_goes_wrong_is_said_without_the_key() {
        let (base, t) = serve(vec![
            ("401 Unauthorized\r\ncontent-type: application/json", json!({"error": {"message": "bad key sk-test-123456"}}).to_string()),
            (SSE, events(&[json!({"choices": [{"delta": {"content": "x"}}]}), json!({"error": {"message": "overloaded"}})])),
            ("302 Found\r\nlocation: https://elsewhere.example/v1", String::new()),
        ]);
        let p = provider(Format::OpenaiChat, &base);
        let a = Ask { turns: vec![Turn::user("hi")], ..Ask::default() };
        assert_eq!(ask(&p, "m", &a, &mut |_| true), Err("密钥不对，或者没有权限：bad key ***".into()));
        assert_eq!(ask(&p, "m", &a, &mut |_| true), Err("overloaded".into()));
        assert!(models(&p).unwrap_err().contains("https://elsewhere.example/v1"));
        assert_eq!(t.join().unwrap().len(), 3);
        // (a service elsewhere is not asked without a key)
        let bare = Provider { base: "https://x.example/v1".into(), ..Provider::default() };
        assert_eq!(models(&bare), Err("还没填密钥".into()));
    }

    #[test]
    fn listening_stops_when_told_to() {
        let (base, t) = serve(vec![(SSE, events(&[json!({"choices": [{"delta": {"content": "one"}}]}), json!({"choices": [{"delta": {"content": "two"}}]})]))]);
        let got = ask(&provider(Format::OpenaiCompatible, &base), "m", &Ask { turns: vec![Turn::user("hi")], ..Ask::default() }, &mut |_| false).unwrap();
        assert_eq!(got.text, "one");
        t.join().unwrap();
    }

    #[test]
    fn lists_of_models_are_read_however_they_come() {
        let m = parse_models(&json!({"data": [
            {"id": "gpt-4o", "context_length": 128000, "top_provider": {"max_completion_tokens": 16384}},
            {"id": "plain", "name": "Plain", "architecture": {"input_modalities": ["text", "image"]}},
            {"id": "gpt-4o"}, {"nothing": 1}, "bare"
        ]}));
        let seen: Vec<(&str, &str, u64, u64, bool)> = m.iter().map(|m| (m.id.as_str(), m.name.as_str(), m.context, m.output, m.vision)).collect();
        assert_eq!(seen, [("gpt-4o", "", 128000, 16384, true), ("plain", "Plain", 0, 0, true), ("bare", "", 0, 0, false)]);
        let g = parse_models(&json!({"models": [{"name": "models/gemini-x", "displayName": "Gemini X", "inputTokenLimit": 1000, "outputTokenLimit": 10}]}));
        assert_eq!((g[0].id.as_str(), g[0].name.as_str(), g[0].context, g[0].output), ("gemini-x", "Gemini X", 1000, 10));
        assert_eq!(parse_models(&json!({"result": {"items": [{"model": "a"}]}})).len(), 1);
        assert_eq!(parse_models(&json!(["a", "b"])).len(), 2);
        assert!(parse_models(&json!({"ok": true})).is_empty());
    }

    /// Anthropic's own list, or a relay's that only knows OpenAI's way of asking.
    #[test]
    fn a_relay_of_anthropics_format_is_asked_again_openais_way() {
        let (base, t) = serve(vec![("404 Not Found", String::new()), (JSON, json!({"data": [{"id": "claude-x"}]}).to_string())]);
        let m = models(&provider(Format::Anthropic, &base)).unwrap();
        assert_eq!(m[0].id, "claude-x");
        let asked = t.join().unwrap();
        assert_eq!((asked[0].0.as_str(), asked[1].0.as_str()), ("GET /v1/models?limit=1000 HTTP/1.1", "GET /v1/models HTTP/1.1"));
        assert!(asked[1].1.iter().any(|h| h.starts_with("authorization: bearer ")));
    }
}
