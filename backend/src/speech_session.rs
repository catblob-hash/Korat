//! Speech of a text that is still being written (a language model's answer as it comes): GET /v1/audio/speech/stream, a WebSocket with the messages of SGLang-Omni's and vLLM-Omni's servers.
//!
//!   -> {"type": "session.config", ..}      the fields of POST /v1/audio/speech without `input` (or below "session"), and: `response_format` (pcm), `stream_audio`: the sound in frames as it is made
//!                                          (pcm; else a whole file a piece), `split_granularity`: "sentence" | "clause", `look_ahead`: every piece knows the one behind it and waits for it (Drama 3)
//!   -> {"type": "input.text", "text": ".."}    as it comes, in any portions;  {"type": "input.commit"}: what is there is a whole piece;  {"type": "input.done"}: the text ends (another may follow)
//!   -> {"type": "session.ping"}, {"type": "session.close"}
//!   <- session.configured; for each piece audio.start {id, sentence_index, sentence_text, format, sample_rate}, binary frames, audio.done {total_bytes, error}; input.committed; session.done; error {message, error_type}
//!
//! A piece is one sentence at first, so that the sound begins early; what has come while it was spoken is one piece then, up to the length the makers cut long texts at. Those servers speak every
//! sentence as a request of its own. Here a model that can (`arriving` in its `can`: Drama 3) hears its first piece and the one before, as in a long text, or all of them in the form its makers trained for
//! text that arrives in pieces (`look_ahead`), so voice and tone go on.

use crate::speech;
use crate::speech_fish::{self, whole};
use crate::state::App;
use anyhow::{anyhow, bail, Result};
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::State;
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::Router;
use base64::Engine as _;
use futures_util::{SinkExt, StreamExt};
use serde_json::{json, Map, Value};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{broadcast, mpsc};

const FIRST: Duration = Duration::from_secs(10);
const IDLE: Duration = Duration::from_secs(300);
/// Characters that may wait to be spoken.
const WAITING: usize = 256 * 1024;
/// Bytes of a piece: as the makers of Drama 3 cut long texts; those with a look ahead are shorter.
const PIECE: usize = 300;
const ROUND: usize = 100;
/// Rounds that are kept in a prompt with a look ahead, by their bytes of text.
const ROUNDS: usize = 3000;

pub fn routes() -> Router<Arc<App>> {
    Router::new().route("/v1/audio/speech/stream", get(open))
}

/// (browsers let any page open a socket to any address, and no CORS rule stands in the way: live.rs)
fn welcome(h: &HeaderMap, origins: &[String]) -> bool {
    let of = |n| h.get(n).and_then(|v: &header::HeaderValue| v.to_str().ok());
    let Some(origin) = of(header::ORIGIN) else { return true };
    let own = origin.split_once("://").is_some_and(|(_, o)| of(header::HOST).is_some_and(|h| h.eq_ignore_ascii_case(o)));
    own || origins.iter().any(|a| a == "*" || a == origin)
}

async fn open(State(app): State<Arc<App>>, h: HeaderMap, ws: WebSocketUpgrade) -> Response {
    let origins = app.serving.as_ref().map(|s| s.origins.clone()).unwrap_or_default();
    if !welcome(&h, &origins) {
        return crate::api::err(StatusCode::FORBIDDEN, "a page of another site: --allowed-origins lets it in").into_response();
    }
    ws.max_message_size(64 << 20).on_upgrade(move |s| talk(app, s))
}

// ------------------------------------------------------------------ the text

/// What has come and is not spoken yet.
#[derive(Default)]
struct Text {
    waiting: String,
    clause: bool,
}

impl Text {
    /// The bytes of the first `most` of it that end where a sentence (a clause) does, `one`: of one alone. 0: none is whole yet. `all`: nothing more comes, its end is one too.
    fn piece(&self, most: usize, one: bool, all: bool) -> usize {
        let t = &self.waiting;
        let ends = |c: char| ".!?。！？…\n".contains(c) || (self.clause && ",，;；:：、".contains(c));
        let (mut i, mut cut, mut words) = (0, 0, false);
        while i < t.len() {
            let rest = &t[i..];
            let c = rest.chars().next().expect("a character");
            if "[<".contains(c) {
                if let Some(n) = whole(rest) {
                    words = true; // (a sound alone is something to say)
                    i += n;
                    continue;
                }
                // (a tag may still be under way; what has gone on for long is none)
                if !all && rest.len() < 200 {
                    return cut;
                }
            }
            i += c.len_utf8();
            words |= c.is_alphanumeric();
            if !ends(c) || !words {
                continue;
            }
            // marks behind it belong to it; behind a point a digit goes on, and what comes next is not known at the text's end
            let more = t[i..].chars().take_while(|c| ends(*c) || "\"'”’»)）】」』".contains(*c)).map(char::len_utf8).sum::<usize>();
            let next = t[i + more..].chars().next();
            if next.is_none() && !all && (c == '.' || c == ',' || c == ':') {
                break;
            }
            if more == 0 && ".,:".contains(c) && next.is_some_and(|n| n.is_ascii_digit()) && t[..i - 1].ends_with(|p: char| p.is_ascii_digit()) {
                continue;
            }
            i += more;
            if cut > 0 && i > most {
                return cut;
            }
            cut = i;
            if one {
                return cut;
            }
        }
        if all && words && (cut == 0 || (!one && t.len() <= most)) { t.len() } else { cut }
    }
    fn take(&mut self, n: usize) -> String {
        let p = self.waiting[..n].trim().to_owned();
        self.waiting.drain(..n);
        p
    }
}

// ------------------------------------------------------------------ the session

enum In {
    Config(Value),
    Text(String),
    Commit,
    Done,
    Ping,
    Close,
    Bad(String),
}

fn event(t: &str) -> In {
    let v: Value = match serde_json::from_str(t) {
        Ok(v) => v,
        Err(e) => return In::Bad(format!("no JSON: {e}")),
    };
    match v["type"].as_str().unwrap_or_default() {
        "session.config" => In::Config(v),
        "input.text" => v["text"].as_str().map_or(In::Bad("input.text has a text".into()), |t| In::Text(t.to_owned())),
        "input.commit" => In::Commit,
        "input.done" => In::Done,
        "session.ping" => In::Ping,
        "session.close" => In::Close,
        t => In::Bad(format!("no message of type {t:?} is known")),
    }
}

/// How this session speaks.
struct How {
    /// a request's fields
    of: Map<String, Value>,
    format: String,
    as_made: bool,
    clause: bool,
    ahead: bool,
    /// pieces hear those before them
    goes_on: bool,
}

async fn config(app: &Arc<App>, v: &Value) -> Result<How> {
    let mut of = match v.get("session") {
        Some(Value::Object(m)) => m.clone(),
        Some(_) => bail!("session is an object"),
        None => v.as_object().cloned().unwrap_or_default().into_iter().filter(|(k, _)| k != "type").collect(),
    };
    of.retain(|_, v| !v.is_null());
    let mut flag = |k: &str| of.remove(k).map(|v| v.as_bool().ok_or_else(|| anyhow!("{k} is true or false"))).transpose().map(|v| v.unwrap_or(false));
    let (as_made, ahead) = (flag("stream_audio")?, flag("look_ahead")?);
    let clause = match of.remove("split_granularity").as_ref().and_then(Value::as_str).unwrap_or("sentence") {
        "sentence" | "none" => false,
        "clause" => true,
        g => bail!("split_granularity is sentence or clause, not {g:?}"),
    };
    let format = of.remove("response_format").and_then(|v| v.as_str().map(str::to_lowercase)).unwrap_or_else(|| "pcm".into());
    if as_made && format != "pcm" {
        bail!("stream_audio goes with response_format pcm");
    }
    for k in ["input", "stream", "async", "stream_format"] {
        if of.contains_key(k) {
            bail!("{k} has no place in a session: its text comes in input.text");
        }
    }
    of.entry("seed").or_insert_with(|| json!(rand::random::<u32>()));
    let mut how = How { of, format, as_made, clause, ahead, goes_on: false };
    // (what it asks for wrongly is said now, not with the first sentence)
    let family = speech::fits(app, how.request("One.", &[], None)).await?;
    how.goes_on = family == speech_fish::FAMILY;
    if how.ahead && !how.goes_on {
        bail!("look_ahead is Drama 3's");
    }
    Ok(how)
}

impl How {
    fn request(&self, text: &str, spoken: &[(String, Value)], next: Option<&str>) -> Value {
        let mut r = self.of.clone();
        r.insert("input".into(), json!(text));
        r.insert("response_format".into(), json!(self.format));
        if self.as_made {
            r.insert("stream_format".into(), json!("audio"));
        }
        if self.goes_on {
            if !spoken.is_empty() {
                r.insert("spoken".into(), spoken.iter().map(|(t, c)| json!({"input": t, "codes": c})).collect());
            }
            if let Some(n) = next {
                r.insert("next".into(), json!(n));
            }
        }
        Value::Object(r)
    }
}

type Out = mpsc::Sender<Message>;
async fn say(out: &Out, v: Value) -> bool {
    out.send(Message::Text(v.to_string().into())).await.is_ok()
}
async fn wrong(out: &Out, why: impl std::fmt::Display) -> bool {
    say(out, json!({"type": "error", "message": why.to_string(), "error_type": "BadRequestError"})).await
}

/// One piece: its messages, its sound; what the next one hears of it (its codes), None: it failed.
async fn speak(app: &Arc<App>, how: &How, text: &str, body: Value, id: &str, index: usize, out: &Out) -> Result<Option<Value>> {
    let begin = |rate: Value| json!({"type": "audio.start", "id": id, "sentence_index": index, "sentence_text": text, "format": how.format, "sample_rate": rate});
    let (job, mut rx) = speech::begin(app, body).await?;
    // (whoever listens is gone: nobody waits for the rest)
    struct Gone(Option<(Arc<App>, String)>);
    impl Drop for Gone {
        fn drop(&mut self) {
            if let Some((app, id)) = self.0.take() {
                tokio::spawn(async move { crate::graph::cancel(&app, &id).await });
            }
        }
    }
    let mut gone = Gone(Some((app.clone(), job.clone())));
    let (mut sent, mut started) = (0usize, false);
    loop {
        let ev = match rx.recv().await {
            Ok(ev) => ev,
            Err(broadcast::error::RecvError::Lagged(_)) => continue,
            Err(_) => bail!("the job vanished"),
        };
        match ev["event"].as_str() {
            Some("sound") if how.as_made && ev["from"].as_u64() == Some(sent as u64) => {
                if !std::mem::replace(&mut started, true) && !say(out, begin(ev["sample_rate"].clone())).await {
                    return Ok(None);
                }
                let sound = base64::engine::general_purpose::STANDARD.decode(ev["audio"].as_str().unwrap_or(""))?;
                sent += sound.len() / 2;
                if out.send(Message::Binary(sound.into())).await.is_err() {
                    return Ok(None);
                }
            }
            Some("done") => break,
            Some(e @ ("error" | "cancelled")) => {
                gone.0 = None;
                bail!("{}", ev["message"].as_str().unwrap_or(e));
            }
            _ => {}
        }
    }
    gone.0 = None;
    let file = app.jobs.lock().unwrap().get(&job).and_then(|j| j.files.first().cloned()).ok_or_else(|| anyhow!("nothing was made"))?;
    if !started {
        say(out, begin(file.params["sample_rate"].clone())).await;
    }
    // (samples without a head: what has not been heard yet of the finished file)
    let rest = if how.as_made { file.bytes.get(44 + sent * 2..).unwrap_or_default() } else { &file.bytes[..] };
    if !rest.is_empty() {
        let _ = out.send(Message::Binary(rest.to_vec().into())).await;
    }
    say(out, json!({"type": "audio.done", "id": id, "sentence_index": index, "total_bytes": sent * 2 + rest.len(), "error": false})).await;
    Ok(Some(file.params["codes"].clone()))
}

async fn talk(app: Arc<App>, socket: WebSocket) {
    let (mut sink, mut from) = socket.split();
    let (out, mut messages) = mpsc::channel::<Message>(64);
    let writer = tokio::spawn(async move {
        while let Some(m) = messages.recv().await {
            if sink.send(m).await.is_err() {
                return;
            }
        }
        let _ = sink.close().await;
    });
    // (read while a piece is spoken: the text goes on, and a listener that leaves ends it)
    let (to, mut input) = mpsc::channel::<In>(1024);
    let reader = tokio::spawn(async move {
        while let Some(Ok(m)) = from.next().await {
            let e = match m {
                Message::Text(t) => event(t.as_str()),
                Message::Binary(_) => In::Bad("messages are JSON in text frames".into()),
                Message::Close(_) => break,
                _ => continue,
            };
            if to.send(e).await.is_err() {
                break;
            }
        }
    });
    let mut reader = reader;
    let id = format!("speech_ws_{}", uuid::Uuid::new_v4().simple());
    let mut session = Session { app: &app, out: &out, id, how: None, text: Text::default(), spoken: vec![], index: 0 };
    tokio::select! {
        _ = session.go(&mut input) => {}
        // (the reader ends with the connection)
        _ = &mut reader => {}
    }
    reader.abort();
    drop(out);
    let _ = tokio::time::timeout(Duration::from_secs(5), writer).await;
}

struct Session<'a> {
    app: &'a Arc<App>,
    out: &'a Out,
    id: String,
    how: Option<How>,
    text: Text,
    /// what was said, and its codes: what the next piece hears of it
    spoken: Vec<(String, Value)>,
    /// pieces of this text
    index: usize,
}

impl Session<'_> {
    /// Speaks the next piece if there is a whole one (`all`: what is left is one).
    async fn next(&mut self, all: bool) -> bool {
        let Some(h) = &self.how else { return false };
        let most = if h.ahead { ROUND } else { PIECE };
        let n = self.text.piece(most, self.index == 0 && !h.ahead, all);
        if n == 0 {
            return false;
        }
        // with a look ahead a piece waits for the one behind it
        let mut behind = Text { waiting: self.text.waiting[n..].to_owned(), clause: self.text.clause };
        let k = if h.ahead { behind.piece(most, false, all) } else { 0 };
        if h.ahead && k == 0 && !all {
            return false;
        }
        let after = h.ahead.then(|| behind.take(k));
        let piece = self.text.take(n);
        let id = format!("{}-{}", self.id, self.index);
        match speak(self.app, h, &piece, h.request(&piece, &self.spoken, after.as_deref()), &id, self.index, self.out).await {
            Ok(Some(codes)) if h.goes_on => {
                self.spoken.push((piece, codes));
                if h.ahead {
                    while self.spoken.iter().map(|s| s.0.len()).sum::<usize>() > ROUNDS {
                        self.spoken.remove(0);
                    }
                } else if self.spoken.len() > 2 {
                    self.spoken.remove(1);
                }
            }
            Ok(_) => {}
            Err(e) => {
                wrong(self.out, format!("{e:#}")).await;
                say(self.out, json!({"type": "audio.done", "id": id, "sentence_index": self.index, "total_bytes": 0, "error": true})).await;
            }
        }
        self.index += 1;
        true
    }

    async fn go(&mut self, input: &mut mpsc::Receiver<In>) {
        let (mut committed, mut segment, mut utterance) = (0usize, 0usize, 0usize);
        let mut end: Option<In> = None; // a message that waits until the text before it is spoken
        loop {
            // all the text that has come while something was spoken belongs to the next piece
            while end.is_none() {
                match input.try_recv() {
                    Ok(In::Text(t)) if self.how.is_some() => self.text.waiting += &t,
                    Ok(m) => end = Some(m),
                    Err(_) => break,
                }
            }
            if self.text.waiting.len() > WAITING {
                wrong(self.out, format!("more than {WAITING} bytes of text wait to be spoken")).await;
                return;
            }
            if self.next(matches!(end, Some(In::Commit | In::Done))).await {
                continue;
            }
            let Some(m) = end.take() else {
                match tokio::time::timeout(if self.how.is_some() { IDLE } else { FIRST }, input.recv()).await {
                    Ok(Some(In::Text(t))) if self.how.is_some() => self.text.waiting += &t,
                    Ok(Some(m)) => end = Some(m),
                    Ok(None) => return,
                    Err(_) => {
                        wrong(self.out, if self.how.is_some() { "nothing came for a long time" } else { "session.config did not come" }).await;
                        return;
                    }
                }
                continue;
            };
            let on = match m {
                In::Config(v) => match config(self.app, &v).await {
                    Ok(h) => {
                        let v = json!({"type": "session.configured", "session_id": self.id, "response_format": h.format, "stream_audio": h.as_made, "split_granularity": if h.clause { "clause" } else { "sentence" }, "look_ahead": h.ahead});
                        self.text.clause = h.clause;
                        self.how = Some(h);
                        self.spoken.clear();
                        say(self.out, v).await
                    }
                    Err(e) => wrong(self.out, format!("{e:#}")).await && self.how.is_some(),
                },
                In::Bad(e) => wrong(self.out, e).await && self.how.is_some(),
                In::Ping => say(self.out, json!({"type": "session.pong"})).await,
                In::Close => return,
                _ if self.how.is_none() => {
                    wrong(self.out, "the first message is session.config").await;
                    false
                }
                In::Text(_) => true,
                In::Commit => {
                    self.text.waiting.clear(); // (marks alone)
                    let v = json!({"type": "input.committed", "session_id": self.id, "segment_index": segment, "segment_sentences": self.index - committed, "total_sentences": self.index});
                    (committed, segment) = (self.index, segment + 1);
                    say(self.out, v).await
                }
                In::Done => {
                    self.text.waiting.clear();
                    let v = json!({"type": "session.done", "session_id": self.id, "utterance_index": utterance, "total_sentences": self.index});
                    (self.index, committed, segment, utterance) = (0, 0, 0, utterance + 1);
                    self.spoken.clear();
                    say(self.out, v).await
                }
            };
            if !on {
                return;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What is cut off a text that has come this far.
    fn cut(t: &str, most: usize, one: bool, all: bool) -> (String, String) {
        let mut x = Text { waiting: t.into(), clause: false };
        let n = x.piece(most, one, all);
        let p = x.take(n);
        (p, x.waiting)
    }

    #[test]
    fn whole_sentences_as_they_come() {
        let first = |t: &str| cut(t, 300, true, false).0;
        for (t, p) in [
            ("It was late", ""), ("It was late.", ""), ("It was late. ", "It was late."), ("It was late. The hall was empty. ", "It was late."), ("Wait... what? No.", "Wait..."), ("Really?!\" she said", "Really?!\""),
            // what comes behind a point is not known yet; a number's is none
            ("It costs 3.", ""), ("It costs 3.14 now. So", "It costs 3.14 now."), ("他来了。她", "他来了。"), ("他来了。", "他来了。"),
            // tags stay whole, open ones wait
            ("[sighs. deeply] Yes. And", "[sighs. deeply] Yes."), ("[sighs. dee", ""), ("So. [sighs", "So."), ("<whisper>Do. it.</whisper> Now. And", "<whisper>Do. it.</whisper> Now."), ("<|speaker:1|> Hi! And", "<|speaker:1|> Hi!"),
            // marks alone say nothing
            ("... ", ""), ("...Well. Yes", "...Well."), ("Ann: Hi\nTom: Oh", "Ann: Hi"),
        ] {
            assert_eq!(first(t), p, "{t:?}");
        }
        // (behind the first one: as many as fit)
        assert_eq!(cut("One. Two! Three? Four", 300, false, false), ("One. Two! Three?".into(), " Four".into()));
        assert_eq!(cut("One. Two! Three? Four", 10, false, false), ("One. Two!".into(), " Three? Four".into()));
        // a text that ends
        assert_eq!(cut("One. Two", 300, false, true).0, "One. Two");
        assert_eq!(cut("One. Two", 6, false, true), ("One.".into(), " Two".into()));
        assert_eq!(cut(" Two", 6, false, true).0, "Two");
        assert_eq!(cut("[sighs", 300, false, true).0, "[sighs");
        assert_eq!(cut(" ... ", 300, false, true).0, "");
        let mut x = Text { waiting: "First, second; 1,000 of them, and".into(), clause: true };
        let n = x.piece(300, true, false);
        assert_eq!(x.take(n), "First,");
        assert_eq!({ let n = x.piece(300, false, false); x.take(n) }, "second; 1,000 of them,");
    }

    /// However a text is cut up on its way, the same words are said, none twice.
    #[test]
    fn nothing_is_lost() {
        let t = "It was late. The hall, all 3.5 m of it, was empty... \"Hello?\" [sighs] Nobody <whisper>answered. Not one.</whisper>\nHe left! 他走了。门关上了";
        for step in 1..17 {
            for (most, one) in [(20, true), (60, false), (300, false)] {
                let (mut x, mut said) = (Text::default(), Vec::new());
                let c: Vec<char> = t.chars().collect();
                for p in c.chunks(step) {
                    x.waiting.extend(p);
                    loop {
                        let n = x.piece(most, one, false);
                        if n == 0 {
                            break;
                        }
                        said.push(x.take(n));
                    }
                }
                loop {
                    let n = x.piece(most, one, true);
                    if n == 0 {
                        break;
                    }
                    said.push(x.take(n));
                }
                let bare = |t: &str| t.chars().filter(|c| !c.is_whitespace()).collect::<String>();
                assert_eq!(bare(&said.concat()), bare(t), "{step} {most}");
                assert!(said.iter().any(|p| p.contains("<whisper>answered. Not one.</whisper>")) && said.iter().any(|p| p.contains("3.5 m")), "{said:?}");
            }
        }
    }

    #[test]
    fn messages() {
        assert!(matches!(event(r#"{"type": "input.text", "text": "a"}"#), In::Text(t) if t == "a"));
        assert!(matches!(event(r#"{"type": "input.text"}"#), In::Bad(_)) && matches!(event("x"), In::Bad(_)) && matches!(event(r#"{"type": "?"}"#), In::Bad(_)));
        let h = How { of: serde_json::from_value(json!({"model": "a", "seed": 3})).unwrap(), format: "pcm".into(), as_made: true, clause: false, ahead: true, goes_on: true };
        assert_eq!(h.request("B.", &[("A.".into(), json!("codes"))], Some("C.")), json!({"model": "a", "seed": 3, "input": "B.", "response_format": "pcm", "stream_format": "audio", "spoken": [{"input": "A.", "codes": "codes"}], "next": "C."}));
    }
}
