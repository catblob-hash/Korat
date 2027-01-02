//! Chat templates supplied by language plugins.
//!
//! What the template can do is found out by rendering small conversations with it, not by the model's name: whether it
//! takes functions, how it wants earlier calls given (their arguments as a map or as text; ids of nine characters),
//! how the model then writes its own (replies.rs), whether thinking can be turned on and off, what ends a turn.

use crate::asked;
use crate::jinja::{self, Clock};
use crate::llm::Effort;
use crate::openai::{ChatMsg, ChatOpts};
use crate::replies::Style;
use crate::sight::{Bit, What};
use crate::tools::{Json, Tool};
use anyhow::{anyhow, bail, Result};
use minijinja::{value::Value as Jv, Environment};
use serde_json::Value;

/// Whether a model thinks before it answers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Thinks {
    No,
    Always,
    /// as asked
    Switch,
}

/// How earlier calls go to the template.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Args {
    /// a map (transformers' way)
    Map,
    /// JSON in a string
    Text,
    /// in the turn's own text: the template shows no calls
    Written,
}

/// The `content` of a turn that only calls.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Empty {
    Missing,
    Text,
    Null,
}

/// How a conversation with calls is given.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Shape {
    args: Args,
    empty: Empty,
    /// ids of nine letters and digits (Mistral)
    short: bool,
    /// a message that came in pieces goes in as they are (else as one text)
    pieces: bool,
}

const PLAIN: Shape = Shape { args: Args::Map, empty: Empty::Text, short: false, pieces: false };

pub struct Template {
    env: Environment<'static>,
    /// bos_token, eos_token, ... (tokenizer_config.json)
    specials: Vec<(String, String)>,
    /// a template of its own for requests with functions ("tool_use")
    tool_use: bool,
    /// the message text as a list of parts
    parts: bool,
    /// it writes something between two texts of one message
    joins: bool,
    /// `developer` is a role it knows
    developer: bool,
    /// the variables that turn thinking on and off
    switches: Vec<&'static str>,
    /// how much it thinks
    effort: Option<Efforts>,
    /// it reads what a turn thought as `reasoning`
    reasoning: bool,
    /// a turn that calls has a text or a thinking, not both
    lone: bool,
    /// it shows one call a turn, whatever there are
    single: bool,
    takes_tools: bool,
    /// None: earlier calls and their results cannot be shown
    shape: Option<Shape>,
    /// how the model writes calls
    pub calls: Option<Style>,
    pub thinks: Thinks,
    /// the model writes its replies in messages (atem.rs)
    pub messages: bool,
    /// it says itself where a prompt is worth keeping (`keep()`)
    pub keeps: bool,
    /// what the thinking stands between
    pub tags: (&'static str, &'static str),
    /// what follows an assistant turn's text (its end token)
    pub after: String,
}

/// The tags models think between.
const TAGS: &[(&str, &str)] = &[("<think>", "</think>"), ("[THINK]", "[/THINK]")];
/// The variables that say how much a model thinks (the second: the first Muse Glimmer's).
const EFFORT: [&str; 2] = ["reasoning_effort", "reasoning_strength"];

/// A template's words for how much the model thinks, in its variable `by`. `low`, `medium`: also what stands for it where that is no measure of its own.
#[derive(Clone, Copy, Debug, Default)]
struct Efforts {
    by: &'static str,
    off: Option<&'static str>,
    low: Option<&'static str>,
    medium: Option<&'static str>,
    high: Option<&'static str>,
    most: Option<&'static str>,
    /// low and medium are measures of their own
    own: (bool, bool),
}
/// Words that turn the thinking off in one of them, where the prompt then closes it.
const NONE: &[&str] = &["none", "off", "minimal", "low"];
/// Names a request cannot give the template.
const RESERVED: &[&str] = &["messages", "tools", "add_generation_prompt", "chat_template", "tokenize"];

// (the conversations it is tried on)
const ASK: &str = "korat-ask";
const REPLY: &str = "korat-reply";
const RESULT: &str = "korat-result";
const FUNCTION: &str = "korat_function";
const ARGUMENT: &str = "korat-argument";
const ID: &str = "call_0123456789abcdef01234567";
const SECOND: &str = "korat-second";
const THOUGHT: &str = "korat-thought";

fn msg(role: &str, text: &str) -> ChatMsg {
    ChatMsg { role: role.into(), text: text.into(), ..Default::default() }
}

fn probe_tool() -> Tool {
    let s = |v: &str| Json::Leaf(v.into());
    let m = |v: Vec<(&str, Json)>| Json::Map(v.into_iter().map(|(k, v)| (k.to_owned(), v)).collect());
    let q = m(vec![("type", s("string")), ("description", s("korat-parameter"))]);
    let p = m(vec![("type", s("object")), ("properties", m(vec![("q", q)])), ("required", Json::List(vec![s("q")]))]);
    Tool { name: FUNCTION.into(), strict: false, spec: m(vec![("type", s("function")), ("function", m(vec![("name", s(FUNCTION)), ("description", s("korat-description")), ("parameters", p)]))]) }
}

fn call_turn(text: &str) -> ChatMsg {
    let args = Json::Map(vec![("q".into(), Json::Leaf(ARGUMENT.into()))]);
    ChatMsg { calls: vec![crate::tools::Call::new(ID, FUNCTION, &args)], ..msg("assistant", text) }
}

fn result_turn(text: &str) -> ChatMsg {
    ChatMsg { call_id: Some(ID.into()), ..msg("tool", text) }
}

/// JSON as a template sees it.
fn value(j: &Json) -> Jv {
    match j {
        Json::Leaf(Value::Null) => Jv::from(()),
        Json::Leaf(Value::Bool(b)) => Jv::from(*b),
        Json::Leaf(Value::Number(n)) => n.as_i64().map(Jv::from).or(n.as_u64().map(Jv::from)).unwrap_or_else(|| Jv::from(n.as_f64().unwrap_or(0.0))),
        Json::Leaf(Value::String(s)) => Jv::from(s.as_str()),
        Json::Leaf(v) => value(&Json::from(v)),
        Json::List(l) => Jv::from(l.iter().map(value).collect::<Vec<_>>()),
        Json::Map(m) => Jv::from_pairs(m.iter().map(|(k, v)| (k.as_str(), value(v)))),
    }
}

/// An id of nine letters and digits: the one given where it is one, else always the same one for it.
fn short_id(id: &str) -> String {
    if id.len() == 9 && id.bytes().all(|c| c.is_ascii_alphanumeric()) {
        return id.to_owned();
    }
    let mut h = id.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x0100_0000_01b3));
    const A: &[u8; 62] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    (0..9)
        .map(|_| {
            let c = A[(h % 62) as usize] as char;
            h /= 62;
            c
        })
        .collect()
}

/// An error a user can act on: what the template says (raise_exception), or where it failed.
fn said(e: minijinja::Error) -> anyhow::Error {
    let what = e.detail().map(str::to_owned).unwrap_or_else(|| e.kind().to_string());
    match (e.kind(), e.line()) {
        (minijinja::ErrorKind::InvalidOperation, _) | (_, None) => anyhow!("the model's chat template: {what}"),
        (k, Some(l)) => anyhow!("the model's chat template, line {l}: {k}: {what}"),
    }
}

/// The length of what two texts begin with alike.
fn alike(a: &str, b: &str) -> usize {
    let mut n = a.bytes().zip(b.bytes()).take_while(|(x, y)| x == y).count();
    while !a.is_char_boundary(n) {
        n -= 1;
    }
    n
}

#[cfg(test)]
/// Muse Glimmer 1.5's, as its makers publish it (meta-models/Muse-Glimmer-1.5-30B, Apache-2.0): for its weights alone.
pub(crate) const MUSE: &str = include_str!("muse.jinja");

impl Template {
    /// `templates` by name ("default", "tool_use").
    pub fn new(templates: Vec<(String, String)>, specials: Vec<(String, String)>, clock: Clock) -> Result<Self> {
        let env = jinja::environment(&templates, clock).map_err(said)?;
        if env.get_template("default").is_err() {
            bail!("several chat templates and none of them the default");
        }
        let has = |s: &str| templates.iter().any(|(_, t)| t.contains(s));
        let mut me = Self {
            env,
            specials,
            tool_use: templates.iter().any(|(n, _)| n == "tool_use"),
            parts: false,
            joins: false,
            developer: has("developer"),
            switches: ["enable_thinking", "thinking"].into_iter().filter(|s| templates.iter().any(|(_, t)| names(t, s))).collect(),
            effort: None,
            reasoning: false,
            lone: false,
            single: false,
            takes_tools: false,
            shape: None,
            calls: None,
            thinks: Thinks::No,
            messages: false,
            keeps: has("keep()"),
            tags: TAGS[0],
            after: String::new(),
        };
        let none = ChatOpts::default();
        let ask = || msg("user", ASK);
        let shown = |r: &Result<String>, what: &[&str]| r.as_ref().is_ok_and(|t| what.iter().all(|w| t.contains(w)));
        // the text of a message: a string, or a list of parts
        if !shown(&me.text(&[ask()], &none, &PLAIN, true), &[ASK]) {
            me.parts = true;
            if !shown(&me.text(&[ask()], &none, &PLAIN, true), &[ASK]) {
                me.parts = false;
            }
        }
        // a message in pieces, for a template that knows pictures
        let two = ChatMsg { parts: vec![Bit::Text(ASK.into()), Bit::Text(REPLY.into())], ..msg("user", &format!("{ASK}{REPLY}")) };
        me.joins = has("image") && me.text(&[two], &none, &Shape { pieces: true, ..PLAIN }, true).is_ok_and(|t| t.split_once(ASK).is_some_and(|(_, t)| t.contains(REPLY) && !t.starts_with(REPLY)));
        // (a template may put its tags together: they show in what it writes)
        let talk = me.text(&[ask(), msg("assistant", REPLY), ask()], &none, &PLAIN, true).unwrap_or_default();
        me.tags = TAGS.iter().copied().find(|(_, close)| has(close) || talk.contains(close)).unwrap_or(TAGS[0]);
        me.messages = crate::atem::is(&talk);
        if me.messages {
            me.tags = (crate::atem::TO_SELF, crate::atem::EOM);
        }
        // functions
        let with = ChatOpts { tools: std::sync::Arc::new(vec![probe_tool()]), ..Default::default() };
        me.takes_tools = shown(&me.text(&[ask()], &with, &PLAIN, true), &[ASK, FUNCTION]);
        let o = if me.takes_tools { &with } else { &none };
        let told = templates.iter().find(|(n, _)| n == "tool_use").or(templates.first()).and_then(|(_, t)| Style::of(t));
        let past = [ask(), call_turn(""), result_turn(RESULT)];
        for short in [false, true] {
            for (args, empty) in [(Args::Map, Empty::Missing), (Args::Map, Empty::Text), (Args::Map, Empty::Null), (Args::Text, Empty::Null), (Args::Text, Empty::Text), (Args::Text, Empty::Missing)] {
                let shape = Shape { args, empty, short, pieces: false };
                let r = me.text(&past, o, &shape, true);
                if me.shape.is_none() && shown(&r, &[ARGUMENT, RESULT]) {
                    me.shape = Some(shape);
                    // (how they are written: what comes after the question)
                    let before = me.text(&past[..1], o, &shape, false).unwrap_or_default();
                    let r = r.unwrap_or_default();
                    me.calls = Style::of(&r[alike(&before, &r)..]);
                }
            }
        }
        me.calls = me.calls.or(told);
        if me.shape.is_none() && me.calls.is_some() {
            let shape = Shape { args: Args::Written, empty: Empty::Text, short: false, pieces: false };
            me.calls = told;
            if told.is_some() && shown(&me.text(&past, o, &shape, true), &[ARGUMENT, RESULT]) {
                me.shape = Some(shape);
            }
        }
        // what a turn that calls thought, two calls in one turn
        if let Some(shape) = me.shape.filter(|s| s.args != Args::Written) {
            let thought = |t: &str, on: bool| [ask(), ChatMsg { reasoning: on.then(|| THOUGHT.into()), ..call_turn(t) }, result_turn(RESULT)];
            if !shown(&me.text(&thought("", true), o, &shape, true), &[THOUGHT]) {
                me.reasoning = true;
                me.reasoning = shown(&me.text(&thought("", true), o, &shape, true), &[THOUGHT]);
            }
            me.lone = me.text(&thought(REPLY, true), o, &shape, true).is_err() && me.text(&thought(REPLY, false), o, &shape, true).is_ok();
            let mut two = call_turn("");
            two.calls.push(crate::tools::Call::new("call_1123456789abcdef01234567", FUNCTION, &Json::Map(vec![("q".into(), Json::Leaf(SECOND.into()))])));
            me.single = me.text(&[ask(), two, result_turn(RESULT)], o, &shape, true).is_ok_and(|t| t.contains(ARGUMENT) && !t.contains(SECOND));
        }
        // thinking: switched by a variable, by a word, or not at all
        let think = |me: &Self, on: bool| me.text(&[ask()], &ChatOpts { thinking: Some(on), ..Default::default() }, &PLAIN, true).ok();
        let switch = !me.switches.is_empty() && think(&me, true) != think(&me, false);
        if let Some(by) = EFFORT.into_iter().find(|v| templates.iter().any(|(_, t)| names(t, v))) {
            let say = |w: &str| me.text(&[ask()], &ChatOpts { kwargs: vec![(by.to_owned(), Json::Leaf(w.into()))], ..Default::default() }, &PLAIN, true).ok();
            // (the thinking begun and ended behind the question)
            let shut = |w: &str| {
                let t = say(w).unwrap_or_default();
                let t = t.rsplit_once(ASK).map_or("", |x| x.1);
                t.find(me.tags.0).is_some_and(|i| t[i + me.tags.0.len()..].trim_start().starts_with(me.tags.1))
            };
            let off = NONE.iter().copied().find(|w| !switch && shut(w));
            // (Qwen3.8: xhigh, medium, low)
            let high = ["high", "medium"].into_iter().find(|w| say(w).is_some());
            let low = say("low").map(|_| "low");
            let less = low.is_some() && !shut("low") && say("low") != say("high");
            // (one that only passes the word on: the four have to be named, by it or by the model's card)
            let named = |w: &str| by == EFFORT[1] || has(&format!("'{w}'")) || has(&format!("\"{w}\""));
            let most = ["xhigh", "max"].into_iter().find(|w| named(w) && say(w).is_some());
            let medium = Some("medium").filter(|w| high != Some(*w) && named(w) && say(w).is_some());
            let between = medium.is_some() && say("medium") != say("high");
            me.effort = Some(Efforts { by, off, low, medium, high, most, own: (less, between) });
        }
        me.thinks = if switch || me.effort.is_some_and(|e| e.off.is_some()) {
            Thinks::Switch
        } else if me.messages || has(me.tags.1) || me.text(&[ask()], &none, &PLAIN, true).is_ok_and(|t| t.trim_end().ends_with(me.tags.0)) {
            Thinks::Always
        } else {
            Thinks::No
        };
        // what ends a turn
        if let Some((_, after)) = talk.split_once(REPLY) {
            me.after = after.trim_start().chars().take(64).collect();
        }
        Ok(me)
    }

    pub fn takes_tools(&self) -> bool {
        self.takes_tools && self.calls.is_some()
    }

    /// Ids of calls have nine letters and digits.
    pub fn short_ids(&self) -> bool {
        self.shape.is_some_and(|s| s.short)
    }

    /// How much it can be told to think ([]: nothing to choose).
    pub fn efforts(&self) -> Vec<Effort> {
        let w = self.effort.unwrap_or_default();
        let all = [(Effort::Off, self.thinks == Thinks::Switch || w.off.is_some()), (Effort::Low, w.own.0), (Effort::Medium, w.own.1), (Effort::High, true), (Effort::Xhigh, w.most.is_some())];
        let v: Vec<Effort> = all.into_iter().filter(|e| e.1).map(|e| e.0).collect();
        if self.thinks == Thinks::No || v.len() < 2 { Vec::new() } else { v }
    }

    /// The variable and the word for a request's effort (None: it does not say, or the template has none for it).
    fn word(&self, o: &ChatOpts) -> Option<(&'static str, &'static str)> {
        let w = self.effort?;
        let e = match (o.thinking, o.effort) {
            (Some(false), _) => Effort::Off,
            (_, Some(e)) => e,
            // (thinking without a measure: the one there is, where silence means none)
            (Some(true), None) if w.off.is_some() => Effort::High,
            _ => return None,
        };
        let word = match e {
            // (one that always thinks: as little as it can)
            Effort::Off if self.messages => w.low,
            Effort::Off => w.off,
            Effort::Low => w.low.or(w.high),
            Effort::Medium => w.medium.or(w.high),
            Effort::High => w.high,
            Effort::Xhigh => w.most.or(w.high),
        };
        word.map(|t| (w.by, t))
    }

    /// Whether a request says that the model thinks (None: it does not say).
    fn asked(o: &ChatOpts) -> Option<bool> {
        match (o.thinking, o.effort) {
            (Some(false), _) | (_, Some(Effort::Off)) => Some(false),
            (None, None) => None,
            _ => Some(true),
        }
    }

    fn message(&self, m: &ChatMsg, all: &[ChatMsg], s: &Shape) -> Jv {
        let role = if m.role == "developer" && !self.developer { "system" } else { m.role.as_str() };
        let mut v: Vec<(&str, Jv)> = vec![("role", Jv::from(role))];
        let written = !m.calls.is_empty() && s.args == Args::Written;
        let text = match (&self.calls, written) {
            (Some(Style::Tags), true) => format!("{}\n{}", m.text, crate::tools::calls4(&m.calls)).trim_start().to_owned(),
            (Some(style), true) => m.calls.iter().fold(m.text.clone(), |t, c| format!("{t}{}{}", if t.is_empty() { "" } else { "\n" }, style.write(&c.name, &c.json.dump()))),
            _ => m.text.clone(),
        };
        // (what it said before a call goes to what it thought, where only one of them is taken)
        let both = self.lone && !m.calls.is_empty() && !written && !text.is_empty() && m.reasoning.as_ref().is_some_and(|r| !r.is_empty());
        let (text, thought) = if both { (String::new(), m.reasoning.as_ref().map(|r| format!("{r}\n\n{text}"))) } else { (text, m.reasoning.clone()) };
        let one = |t: &str| Jv::from_pairs([("type", "text"), ("text", t)]);
        let content = |t: &str| {
            if s.pieces && !m.parts.is_empty() && !written {
                return Jv::from(m.parts.iter().map(|b| match (b, b.what()) {
                    (Bit::Text(t), _) => one(t),
                    (_, Some(What::Video)) => Jv::from_pairs([("type", "video")]),
                    _ => Jv::from_pairs([("type", "image")]),
                }).collect::<Vec<_>>());
            }
            if self.parts { Jv::from(vec![one(t)]) } else { Jv::from(t) }
        };
        if !text.is_empty() || m.calls.is_empty() || m.seen() || s.empty == Empty::Text {
            v.push(("content", content(&text)));
        } else if s.empty == Empty::Null {
            v.push(("content", Jv::from(())));
        }
        // (transformers fills in the names other templates read it by)
        if let Some(r) = &thought {
            v.push(("reasoning_content", Jv::from(r.as_str())));
            v.push(("thinking", Jv::from(r.as_str())));
            if self.reasoning {
                v.push(("reasoning", Jv::from(r.as_str())));
            }
        }
        let id = |i: &str| if s.short { short_id(i) } else { i.to_owned() };
        if !m.calls.is_empty() && !written {
            let calls = m.calls.iter().map(|c| {
                let args = if s.args == Args::Text { Jv::from(c.json.dump()) } else { value(&c.json) };
                let function = Jv::from_pairs([("name", Jv::from(c.name.as_str())), ("arguments", args)]);
                Jv::from_pairs([("id", Jv::from(id(&c.id))), ("type", Jv::from("function")), ("function", function)])
            });
            v.push(("tool_calls", Jv::from(calls.collect::<Vec<_>>())));
        }
        if m.role == "tool" {
            let of = m.call_id.as_deref().unwrap_or("");
            let named = || all.iter().flat_map(|a| &a.calls).rev().find(|c| c.id == of).map(|c| c.name.clone());
            if let Some(n) = m.name.clone().or_else(named) {
                v.push(("name", Jv::from(n)));
            }
            v.push(("tool_call_id", Jv::from(id(of))));
        }
        Jv::from_pairs(v)
    }

    /// The conversation as the template writes it; `open`: up to where the model's reply starts.
    fn text(&self, msgs: &[ChatMsg], o: &ChatOpts, s: &Shape, open: bool) -> Result<String> {
        self.written(msgs, o, s, open).map(|t| t.0)
    }

    /// ... and the places it says are worth keeping up to.
    fn written(&self, msgs: &[ChatMsg], o: &ChatOpts, s: &Shape, open: bool) -> Result<(String, Vec<usize>)> {
        let text = self.write(msgs, o, s, open)?;
        if !self.keeps {
            return Ok((text, Vec::new()));
        }
        let (mut out, mut marks) = (String::with_capacity(text.len()), Vec::new());
        for (i, part) in text.split(jinja::KEEP.as_str()).enumerate() {
            if i > 0 {
                marks.push(out.len());
            }
            out += part;
        }
        Ok((out, marks))
    }

    fn write(&self, msgs: &[ChatMsg], o: &ChatOpts, s: &Shape, open: bool) -> Result<String> {
        let mut vars: Vec<(String, Jv)> = self.specials.iter().map(|(k, v)| (k.clone(), Jv::from(v.as_str()))).collect();
        if let Some(on) = Self::asked(o) {
            vars.extend(self.switches.iter().map(|k| ((*k).to_owned(), Jv::from(on))));
        }
        if let Some((by, w)) = self.word(o) {
            vars.push((by.into(), Jv::from(w)));
        }
        // (a schema the answer is held to: a template may say it to the model as well, Muse Glimmer's)
        if let Some(asked::Shape::Schema(s)) = &o.asked.shape {
            let of = Json::Map(vec![("type".into(), Json::Leaf("json_schema".into())), ("json_schema".into(), Json::Map(vec![("schema".into(), s.clone())]))]);
            vars.push(("response_format".into(), value(&of)));
        }
        vars.extend(o.kwargs.iter().filter(|(k, _)| !RESERVED.contains(&k.as_str())).map(|(k, v)| (k.clone(), value(v))));
        let tools = if o.tools.is_empty() { Jv::from(()) } else { Jv::from(o.tools.iter().map(|t| value(&t.spec)).collect::<Vec<_>>()) };
        vars.push(("messages".into(), Jv::from(msgs.iter().map(|m| self.message(m, msgs, s)).collect::<Vec<_>>())));
        vars.push(("tools".into(), tools));
        if !vars.iter().any(|(k, _)| k == "documents") {
            vars.push(("documents".into(), Jv::from(())));
        }
        vars.push(("add_generation_prompt".into(), Jv::from(open)));
        let name = if self.tool_use && !o.tools.is_empty() { "tool_use" } else { "default" };
        self.env.get_template(name).and_then(|t| t.render(Jv::from_pairs(vars))).map_err(said)
    }

    /// A conversation up to its last turn, as it stands in the next one's prompt.
    #[cfg(test)]
    pub fn past(&self, msgs: &[ChatMsg], o: &ChatOpts) -> Result<String> {
        self.text(msgs, o, &self.shape.unwrap_or(PLAIN), false)
    }

    /// A conversation's prompt: its text, whether it ends inside the thinking, and the marks (byte offsets) at which a
    /// prefix is worth keeping (llm.rs `Words::render`). `boundary`: the last place at or before an offset where a
    /// special token starts.
    pub fn render(&self, msgs: &[ChatMsg], o: &ChatOpts, boundary: &dyn Fn(&str, usize) -> Option<usize>) -> Result<(String, bool, Vec<usize>)> {
        if !o.tools.is_empty() && !self.takes_tools() {
            bail!("this model does not call functions: its chat template {} (send no `tools`)", if self.takes_tools { "has the model write calls in a way this server does not read" } else { "takes none" });
        }
        let past = msgs.iter().any(|m| m.role == "tool" || !m.calls.is_empty());
        let shape = match self.shape {
            None if past => bail!("this model's chat template takes no function calls and results"),
            s => s.unwrap_or(PLAIN),
        };
        // (a template that would show the first call alone: each in a turn of its own, its result behind it)
        let apart = if self.single { single(msgs) } else { None };
        let msgs = apart.as_deref().unwrap_or(msgs);
        // (a conversation of texts alone goes in as it always did)
        let shape = Shape { pieces: self.joins || msgs.iter().any(ChatMsg::seen), ..shape };
        let (text, kept) = self.written(msgs, o, &shape, true)?;
        let opened = text.trim_end().ends_with(self.tags.0);
        if self.keeps {
            return Ok((text, opened, kept));
        }
        // Where another conversation parts from this one, by rendering one: always a true prefix of this text. (One
        // that does not render has no mark.)
        let mut marks = Vec::new();
        let mut mark = |other: Vec<ChatMsg>| {
            if let Some(i) = self.text(&other, o, &shape, true).ok().and_then(|t| boundary(&text, alike(&text, &t))) {
                marks.push(i);
            }
        };
        // the next one with the same system message and functions
        let lead = msgs.iter().take_while(|m| matches!(m.role.as_str(), "system" | "developer")).count();
        if (lead > 0 || !o.tools.is_empty()) && lead < msgs.len() {
            mark(msgs[..lead].iter().cloned().chain([msg("user", ASK)]).collect());
        }
        // the next turn of this one
        if crate::llm::multi_turn(msgs) {
            let mut next = msgs.to_vec();
            // (after a result the model may call again: what it thought meanwhile stays then)
            if msgs.last().is_some_and(|m| m.role == "tool") && !o.tools.is_empty() {
                next.extend([call_turn(""), result_turn(RESULT)]);
            } else {
                next.extend([msg("assistant", REPLY), msg("user", ASK)]);
            }
            mark(next);
        }
        marks.sort_unstable();
        marks.dedup();
        marks.retain(|m| *m > 0 && *m < text.len());
        Ok((text, opened, marks))
    }
}

/// A conversation whose turns with several calls are turns of one (None: it has none).
fn single(msgs: &[ChatMsg]) -> Option<Vec<ChatMsg>> {
    msgs.iter().any(|m| m.calls.len() > 1).then(|| {
        let mut out = Vec::new();
        let mut i = 0;
        while i < msgs.len() {
            let m = &msgs[i];
            i += 1;
            if m.calls.len() < 2 {
                out.push(m.clone());
                continue;
            }
            let n = msgs[i..].iter().take_while(|r| r.role == "tool").count();
            let mut results: Vec<&ChatMsg> = msgs[i..i + n].iter().collect();
            i += n;
            for (k, c) in m.calls.iter().enumerate() {
                let turn = ChatMsg { calls: vec![c.clone()], ..m.clone() };
                out.push(if k == 0 { turn } else { ChatMsg { text: String::new(), parts: Vec::new(), reasoning: None, ..turn } });
                let (own, rest) = results.into_iter().partition(|r| r.call_id.as_deref() == Some(&c.id));
                results = rest;
                let own: Vec<&ChatMsg> = own;
                out.extend(own.into_iter().cloned());
            }
            out.extend(results.into_iter().cloned());
        }
        out
    })
}

/// Whether a template's text has `name` as a word of its own.
fn names(t: &str, name: &str) -> bool {
    let word = |c: Option<char>| c.is_some_and(|c| c.is_alphanumeric() || c == '_');
    t.match_indices(name).any(|(i, _)| !word(t[..i].chars().next_back()) && !word(t[i + name.len()..].chars().next()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jinja::Moment;

    /// The clock the expected texts were made at.
    fn clock() -> Moment {
        Moment { year: 2026, month: 3, day: 1, hour: 9, minute: 5, second: 7 }
    }

    /// The fixtures: templates with what transformers' apply_chat_template makes of conversations with them
    /// (testdata/chat_templates.py).
    fn fixtures() -> Json {
        serde_json::from_str(include_str!("../testdata/chat_templates.json")).unwrap()
    }

    fn list(j: Option<&Json>) -> &[Json] {
        match j {
            Some(Json::List(l)) => l,
            _ => &[],
        }
    }

    fn pairs(j: Option<&Json>) -> &[(String, Json)] {
        match j {
            Some(Json::Map(m)) => m,
            _ => &[],
        }
    }

    fn template(t: &Json) -> Template {
        let named = pairs(t.get("templates")).iter().map(|(k, v)| (k.clone(), v.str().unwrap().to_owned())).collect();
        let specials = ["bos_token", "eos_token"].iter().filter_map(|k| Some(((*k).to_owned(), t.get(k)?.str()?.to_owned()))).collect();
        Template::new(named, specials, clock).unwrap_or_else(|e| panic!("{}: {e:#}", t.get("name").unwrap().dump()))
    }

    fn named<'a>(all: &'a Json, name: &str) -> &'a Json {
        list(all.get("templates")).iter().find(|t| t.get("name").and_then(Json::str) == Some(name)).unwrap_or_else(|| panic!("{name}"))
    }

    /// A conversation of the fixtures as a request brings it.
    fn request(all: &Json, on: &str, tools: bool, kwargs: Option<&Json>) -> (Vec<ChatMsg>, ChatOpts) {
        let null = Json::Leaf(Value::Null);
        let body = format!("{{\"messages\": {}, \"tools\": {}}}", all.get("conversations").unwrap().get(on).unwrap().dump(), if tools { all.get("tools").unwrap() } else { &null }.dump());
        let (msgs, tools) = crate::openai::chat_of(body.as_bytes()).unwrap_or_else(|_| panic!("{body}"));
        let thinking = kwargs.and_then(|k| k.get("enable_thinking")).map(|v| *v == Json::Leaf(true.into()));
        let effort = kwargs.and_then(|k| k.get("reasoning_effort").or(k.get("reasoning_strength"))).and_then(Json::str).and_then(|e| Effort::read(&e.into()));
        let mut o = ChatOpts { tools, thinking, effort, ..Default::default() };
        o.asked.shape = kwargs.and_then(|k| k.get("response_format")?.get("json_schema")?.get("schema")).map(|s| asked::Shape::Schema(s.clone()));
        (msgs, o)
    }

    /// A place a text can be cut at, for a test without a tokenizer: before a tag.
    fn tags(t: &str, upto: usize) -> Option<usize> {
        (0..=upto.min(t.len() - 1)).rev().find(|i| ["<|", "<｜", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[SYSTEM_PROMPT]", "[TOOL_CALLS]", "[TOOL_RESULTS]", "<think>", "</s>"].iter().any(|g| t.as_bytes()[*i..].starts_with(g.as_bytes())))
    }

    /// A text without `<tool_call>` blocks behind an assistant turn's own text.
    fn without_calls(t: &str) -> String {
        let (told, talk) = t.split_at(t.find("</tools>").map_or(0, |i| i + t[i..].find("<|im_end|>").unwrap_or(0)));
        let mut out = told.to_owned();
        let mut rest = talk;
        while let Some((a, b)) = rest.split_once("<tool_call>\n") {
            out += a.strip_suffix('\n').filter(|a| !a.ends_with("assistant")).unwrap_or(a);
            rest = b.split_once("\n</tool_call>").map_or("", |x| x.1);
        }
        out + rest
    }

    /// Every case of `all`: how many had the expected text, and what differs.
    fn check(all: &Json) -> (usize, Vec<String>) {
        let (mut same, mut wrong) = (0, Vec::new());
        for t in list(all.get("templates")) {
            let name = t.get("name").unwrap().str().unwrap();
            let me = template(t);
            for c in list(t.get("cases")) {
                let (on, tools) = (c.get("on").unwrap().str().unwrap(), c.get("tools") == Some(&Json::Leaf(true.into())));
                let (msgs, o) = request(all, on, tools, c.get("kwargs"));
                let what = format!("{name}, {on}{}{}", if tools { " with functions" } else { "" }, o.thinking.map(|t| format!(", thinking {t}")).or(o.effort.map(|e| format!(", effort {e:?}"))).unwrap_or_default());
                let got = me.render(&msgs, &o, &tags);
                match (c.get("text").and_then(Json::str), got) {
                    (Some(want), Ok((got, _, marks))) => {
                        // (a template that drops earlier calls without a word: here they are in the turn's text)
                        let bare = if me.shape.is_some_and(|s| s.args == Args::Written) { without_calls(&got) } else { got.clone() };
                        if bare != want {
                            let n = alike(&bare, want);
                            wrong.push(format!("{what}: from {n}\n   got {:?}\n  want {:?}", bare[n..].chars().take(120).collect::<String>(), want[n..].chars().take(120).collect::<String>()));
                            continue;
                        }
                        assert!(marks.windows(2).all(|w| w[0] < w[1]) && marks.iter().all(|m| *m > 0 && *m < got.len() && tags(&got, *m) == Some(*m)), "{what}: {marks:?}");
                        same += 1;
                    }
                    // (transformers leaves out without a word what the template does not take: here it is said)
                    (Some(want), Err(e)) if !want.contains("Weather of a city") && (tools || msgs.iter().any(|m| !m.calls.is_empty())) => assert!(e.to_string().contains("template"), "{what}: {e:#}"),
                    (Some(_), Err(e)) => wrong.push(format!("{what}: {e:#}")),
                    (None, Err(_)) => same += 1,
                    // (a turn that only calls has no content: a template that wants a text gets an empty one)
                    (None, Ok((t, ..))) => assert!(msgs.iter().any(|m| !m.calls.is_empty() && m.text.is_empty()) && t.contains("a1B2c3D4e") | t.contains("sunny") | t.contains("21.5") | t.contains("09:05"), "{what}: {t}"),
                }
            }
        }
        (same, wrong)
    }

    #[test]
    fn as_transformers_renders() {
        let (same, wrong) = check(&fixtures());
        assert!(wrong.is_empty(), "{} differ:\n{}", wrong.len(), wrong.join("\n"));
        assert!(same >= 130, "{same}");
    }

    /// What each template is found to do.
    #[test]
    fn templates_say_what_they_do() {
        let all = fixtures();
        // (whether it thinks, its calls, ids of nine characters, what ends a turn)
        for (name, thinks, calls, short, after) in [
            ("Qwen/Qwen3-8B", Thinks::Switch, Some(Style::Hermes), false, "<|im_end|>"),
            ("Qwen/Qwen2.5-7B-Instruct", Thinks::No, Some(Style::Hermes), false, "<|im_end|>"),
            ("mistralai/Mistral-7B-Instruct-v0.3", Thinks::No, Some(Style::Mistral), true, "</s>"),
            ("mistralai/Mistral-Small-24B-Instruct-2501", Thinks::No, Some(Style::Mistral), true, "</s>"),
            ("deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", Thinks::Always, None, false, "<｜end▁of▁sentence｜>"),
            ("deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", Thinks::Always, None, false, "<｜end▁of▁sentence｜>"),
            ("as Hermes 3", Thinks::No, Some(Style::Hermes), false, "<|im_end|>"),
            ("as Mistral 7B v0.1", Thinks::No, None, false, "</s>"),
            ("meta-models/Muse-Glimmer-1.5-30B", Thinks::Always, Some(Style::Atem), false, "<|eot|>"),
            ("meta-models/Muse-Glimmer-30B", Thinks::Always, Some(Style::Atem), false, "<|eot|>"),
        ] {
            let t = template(named(&all, name));
            assert_eq!((t.thinks, t.takes_tools().then_some(t.calls).flatten(), t.short_ids()), (thinks, calls, short), "{name}");
            assert!(t.after.starts_with(after), "{name}: {}", t.after);
        }
        use Effort::*;
        for (name, efforts) in [
            ("Qwen/Qwen3-8B", &[Off, High][..]),
            ("Qwen/Qwen2.5-7B-Instruct", &[]),
            ("deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", &[]),
            ("Qwen/Qwen3.8-27B", &[Off, Low, High, Xhigh]),
            ("meta-models/Muse-Glimmer-1.5-30B", &[Low, Medium, High, Xhigh]),
            ("meta-models/Muse-Glimmer-30B", &[Low, Medium, High, Xhigh]),
        ] {
            let t = template(named(&all, name));
            assert_eq!((t.efforts(), t.messages), (efforts.to_vec(), name.contains("Muse")), "{name}");
        }
    }

    /// An effort in the words of the template that is asked; one it does not know is the nearest it does.
    #[test]
    fn efforts_in_a_templates_own_words() {
        let src = "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}<|end|>{% endfor %}{% if add_generation_prompt %}{% set e = reasoning_effort | default('high') %}{% if e not in ['none', 'low', 'high'] %}{{ raise_exception('no such effort') }}{% endif %}<|effort:{{ e }}|><think>{% if e == 'none' %}</think>{% endif %}{% endif %}";
        let me = Template::new(vec![("default".into(), src.into())], vec![], clock).unwrap();
        assert_eq!((me.thinks, me.efforts()), (Thinks::Switch, vec![Effort::Off, Effort::Low, Effort::High]));
        let end = |o: ChatOpts| me.render(&[msg("user", "Hi")], &o, &tags).unwrap().0;
        let effort = |e| ChatOpts { effort: Some(e), ..Default::default() };
        let thinking = |t| ChatOpts { thinking: Some(t), ..Default::default() };
        for (o, word) in [(effort(Effort::Off), "none"), (effort(Effort::Low), "low"), (effort(Effort::High), "high"), (effort(Effort::Xhigh), "high"), (thinking(true), "high"), (thinking(false), "none")] {
            let t = end(o);
            assert!(t.contains(&format!("<|effort:{word}|>")) && t.ends_with(if word == "none" { "<think></think>" } else { "<think>" }), "{word}: {t}");
        }
        // what a client says in the template's own words goes before
        let own = ChatOpts { kwargs: vec![("reasoning_effort".into(), Json::Leaf("low".into()))], effort: Some(Effort::High), ..Default::default() };
        assert!(end(own).contains("<|effort:low|>"));
    }

    #[test]
    fn thinking_as_asked() {
        let all = fixtures();
        let render = |name: &str, o: &ChatOpts| template(named(&all, name)).render(&[msg("user", "Hi")], o, &tags).unwrap();
        let effort = |e| ChatOpts { effort: Some(e), ..Default::default() };
        let (on, off) = (render("Qwen/Qwen3-8B", &effort(Effort::High)), render("Qwen/Qwen3-8B", &effort(Effort::Off)));
        assert!(on.0.ends_with("<|im_start|>assistant\n") && !on.1 && off.0.ends_with("<think>\n\n</think>\n\n") && !off.1);
        // (a client's own word for it goes to the template as it is, and before the rest)
        let kw = ChatOpts { kwargs: vec![("enable_thinking".into(), Json::Leaf(false.into())), ("messages".into(), Json::Leaf(1.into()))], effort: Some(Effort::High), ..Default::default() };
        assert_eq!(render("Qwen/Qwen3-8B", &kw).0, off.0);
        // a prompt that opens the thinking; one whose model opens it itself
        for e in [Effort::Off, Effort::High] {
            let (t, opened, _) = render("deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", &effort(e));
            assert!(opened && t.ends_with("<｜Assistant｜><think>\n"));
        }
        assert!(!render("deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", &effort(Effort::High)).1);
    }

    /// The marks: another conversation's prompt that begins the same way, and this one's next turn, really share the
    /// text up to them.
    #[test]
    fn marks_are_shared_prefixes() {
        let all = fixtures();
        let chat = |v: &[(&str, &str)]| v.iter().map(|(r, t)| msg(r, t)).collect::<Vec<_>>();
        let o = ChatOpts::default();
        let one = chat(&[("system", "Be brief."), ("user", "One?")]);
        let other = chat(&[("system", "Be brief."), ("user", "Something else")]);
        let next = chat(&[("system", "Be brief."), ("user", "One?"), ("assistant", "Yes."), ("user", "Two?")]);
        for t in list(all.get("templates")) {
            let name = t.get("name").unwrap().str().unwrap();
            let me = template(t);
            let Ok((p, _, marks)) = me.render(&one, &o, &tags) else { continue };
            let (other, ..) = me.render(&other, &o, &tags).unwrap();
            let (next, ..) = me.render(&next, &o, &tags).unwrap();
            assert!(!marks.is_empty(), "{name}");
            assert!(marks.iter().any(|m| other.starts_with(&p[..*m])), "{name}: {marks:?}");
            assert!(next.starts_with(&p[..*marks.last().unwrap()]), "{name}: {marks:?}");
            // (nothing to keep for a lone question)
            assert!(me.render(&chat(&[("user", "One?")]), &o, &tags).unwrap().2.is_empty(), "{name}");
        }
        let me = template(named(&all, "Qwen/Qwen3-8B"));
        let (p, _, marks) = me.render(&one, &o, &tags).unwrap();
        assert_eq!(marks, [p.find("<|im_start|>user").unwrap(), p.find("<|im_start|>assistant").unwrap()]);
        // functions in front, a result behind: the model may call again
        let (msgs, o) = request(&all, "called", true, None);
        let (p, _, marks) = me.render(&msgs, &o, &tags).unwrap();
        assert_eq!(marks, [p.find("<|im_start|>user").unwrap(), p.rfind("<|im_start|>assistant").unwrap()]);
    }

    #[test]
    fn what_a_template_does_not_take_is_said() {
        let all = fixtures();
        let err = |name: &str, on: &str, tools: bool| {
            let (msgs, o) = request(&all, on, tools, None);
            template(named(&all, name)).render(&msgs, &o, &tags).unwrap_err().to_string()
        };
        assert!(err("deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", "ask", true).contains("does not call functions"));
        assert!(err("as Mistral 7B v0.1", "called", false).contains("takes no function calls"));
        assert_eq!(err("as Mistral 7B v0.1", "system", false), "the model's chat template: Conversation roles must alternate user/assistant/user/assistant/...");
        assert!(Template::new(vec![("default".into(), "{% if %}".into())], vec![], clock).is_err());
        assert!(Template::new(vec![("a".into(), "x".into()), ("b".into(), "y".into())], vec![], clock).is_err());
    }

    /// A conversation of a day's work stays far from what a template may use (jinja.rs FUEL).
    #[test]
    fn long_conversations() {
        let all = fixtures();
        let mut msgs = vec![msg("system", "Be brief.")];
        for i in 0..1500 {
            msgs.extend([msg("user", &format!("{i} {}", "words and more ".repeat(20))), msg("assistant", &"an answer ".repeat(20))]);
        }
        msgs.push(msg("user", "And?"));
        for t in list(all.get("templates")).iter().filter(|t| t.get("name").unwrap().str() != Some("as Mistral 7B v0.1")) {
            let (p, _, marks) = template(t).render(&msgs, &ChatOpts::default(), &tags).unwrap_or_else(|e| panic!("{}: {e:#}", t.get("name").unwrap().dump()));
            assert!(p.len() > 700_000 && marks.last().is_some_and(|m| *m > 700_000), "{} {marks:?}", p.len());
        }
    }

    /// Ids from elsewhere fit a template that wants nine letters and digits, a call's and its result's the same.
    #[test]
    fn ids_of_nine() {
        assert_eq!(short_id("a1B2c3D4e"), "a1B2c3D4e");
        let id = short_id("call_0123456789abcdef01234567");
        assert!(id.len() == 9 && id.bytes().all(|c| c.is_ascii_alphanumeric()) && id != short_id("call_0123456789abcdef01234568"));
        let all = fixtures();
        let me = template(named(&all, "mistralai/Mistral-7B-Instruct-v0.3"));
        let (text, ..) = me.render(&[msg("user", "q"), call_turn(""), result_turn("r")], &ChatOpts::default(), &tags).unwrap();
        let id = short_id(ID);
        assert!(text.contains(&format!("\"id\": \"{id}\"}}]</s>")) && text.contains(&format!("\"call_id\": \"{id}\"}}")), "{text}");
    }

    /// The same of any templates: KORAT_TEMPLATES=<file made by testdata/chat_templates.py>.
    #[test]
    #[ignore]
    fn as_transformers_renders_these() {
        let all: Json = serde_json::from_str(&std::fs::read_to_string(std::env::var("KORAT_TEMPLATES").unwrap()).unwrap()).unwrap();
        for t in list(all.get("templates")) {
            let me = template(t);
            println!("{}: {:?} {:?}, functions {} as {:?}, calls given {:?}, a turn ends {:?}", t.get("name").unwrap().dump(), me.thinks, me.tags, me.takes_tools, me.calls, me.shape, me.after.chars().take(24).collect::<String>());
        }
        let (same, wrong) = check(&all);
        println!("{same} the same");
        assert!(wrong.is_empty(), "{} differ:\n{}", wrong.len(), wrong.join("\n"));
    }
}
