//! What a generation request says beyond the fields every server has (openai.rs `ChatOpts`): the rarer samplers, probabilities, several answers, the shape of the answer, which function has to
//! be called, a budget for the thinking. By the names of OpenAI, vLLM, SGLang, llama.cpp and Anthropic; made into the fields korat-llm reads (engine/src/llm/serve.cpp).

use crate::llm::Words;
use crate::shape::{self, Must};
use crate::tools::{Json as Ordered, Tool};
use serde::Deserialize;
use serde_json::{json, Map, Value};

type Out<T> = Result<T, String>;

/// The most answers to one prompt: each has a place in the batch and K / V of its own from its first token on.
const ANSWERS: u64 = 16;
/// The likeliest tokens a place can be asked for (OpenAI: 20).
const TOP: u64 = 100;

/// What an answer has to look like.
#[derive(Clone, Debug, PartialEq)]
pub enum Shape {
    Schema(Ordered),
    /// any JSON object
    Object,
    Regex(String),
    Choice(Vec<String>),
    /// GBNF, as it is
    Grammar(String),
    /// free text with pieces of a form in it (shape_tags.rs)
    Tags(Ordered),
}

#[derive(Default, Clone, Debug)]
pub struct Asked {
    /// sampling fields that go to the engine under their own names
    pub more: Map<String, Value>,
    /// more tokens that end the answer
    pub stop_ids: Vec<u32>,
    /// the stop string stays in the text
    pub keep_stop: bool,
    /// probabilities of the answer's tokens, and this many of the likeliest at each place
    pub logprobs: Option<u32>,
    /// ... of the prompt's
    pub prompt_logprobs: Option<u32>,
    /// answers to the prompt (0: one)
    pub n: usize,
    pub shape: Option<Shape>,
    /// a function has to be called
    pub must: Option<Must>,
    /// one call a turn
    pub one_call: bool,
    /// the most tokens of thinking
    pub budget: Option<u32>,
    /// adapters by name (or by their number, llama.cpp's way) with their strengths; None: as the model was started
    pub lora: Option<Vec<(String, f64)>>,
}

/// The parts of a body whose keys have an order that counts: schemas.
#[derive(Deserialize, Default)]
struct Ask {
    #[serde(default)]
    response_format: Option<Ordered>,
    #[serde(default)]
    structured_outputs: Option<Ordered>,
    #[serde(default)]
    guided_json: Option<Ordered>,
    #[serde(default)]
    json_schema: Option<Ordered>,
    /// Anthropic's
    #[serde(default)]
    output_config: Option<Ordered>,
    #[serde(default)]
    output_format: Option<Ordered>,
    /// Responses'
    #[serde(default)]
    text: Option<Ordered>,
}

/// A schema given as itself or as JSON in a string.
fn schema(v: &Ordered) -> Out<Shape> {
    match v.str() {
        Some(s) => serde_json::from_str(s).map(Shape::Schema).map_err(|e| format!("the schema is not JSON: {e}")),
        None => Ok(Shape::Schema(v.clone())),
    }
}

/// {"type": "json_schema", ..} in the forms there are.
fn format(v: &Ordered) -> Out<Option<Shape>> {
    match v.get("type").and_then(Ordered::str) {
        None | Some("text") => Ok(None),
        Some("json_object") => match v.get("schema") {
            // (llama.cpp's form)
            Some(s) => schema(s).map(Some),
            None => Ok(Some(Shape::Object)),
        },
        Some("json_schema") => {
            let s = v.get("json_schema").and_then(|j| j.get("schema")).or_else(|| v.get("schema")).ok_or("a format of type json_schema without a schema")?;
            schema(s).map(Some)
        }
        Some("regex") => v.get("pattern").and_then(Ordered::str).map(|p| Some(Shape::Regex(p.to_owned()))).ok_or_else(|| "a format of type regex without a pattern".into()),
        Some("grammar" | "ebnf") => v.get("grammar").or(v.get("definition")).and_then(Ordered::str).map(|p| Some(Shape::Grammar(p.to_owned()))).ok_or_else(|| "a format of type grammar without one".into()),
        Some("structural_tag") => tags(v).map(Some),
        Some(t) => Err(format!("an answer's format of type {t} is not supported (text, json_object, json_schema, regex, grammar, structural_tag)")),
    }
}

/// A structural tag: as itself, as JSON in a string, or one format of it.
fn tags(v: &Ordered) -> Out<Shape> {
    if let Some(s) = v.str() {
        return tags(&serde_json::from_str(s).map_err(|e| format!("the structural tag is not JSON: {e}"))?);
    }
    let whole = v.get("format").is_some() || v.get("structures").is_some();
    if !whole && v.get("type").and_then(Ordered::str) == Some("structural_tag") {
        return Err("a structural tag without a format".into());
    }
    Ok(Shape::Tags(if whole { v.clone() } else { Ordered::Map(vec![("format".into(), v.clone())]) }))
}

fn texts(v: &Ordered) -> Option<Vec<String>> {
    match v {
        Ordered::List(l) => l.iter().map(|s| s.str().map(str::to_owned)).collect(),
        _ => None,
    }
}

fn shape_of(b: &Value, body: &[u8]) -> Out<Option<Shape>> {
    const NAMES: &[&str] = &["response_format", "structured_outputs", "guided_json", "json_schema", "output_config", "output_format", "text"];
    let a: Ask = if NAMES.iter().any(|k| b.get(*k).is_some_and(|v| !v.is_null())) { serde_json::from_slice(body).map_err(|e| format!("the answer's format: {e}"))? } else { Ask::default() };
    let mut all: Vec<Shape> = Vec::new();
    for f in [&a.response_format, &a.output_format].into_iter().flatten().chain(a.output_config.as_ref().and_then(|c| c.get("format"))).chain(a.text.as_ref().and_then(|c| c.get("format"))) {
        all.extend(format(f)?);
    }
    if let Some(s) = a.guided_json.as_ref().or(a.json_schema.as_ref()) {
        all.push(schema(s)?);
    }
    if let Some(s) = &a.structured_outputs {
        let Ordered::Map(m) = s else { return Err("structured_outputs: an object is wanted".into()) };
        for (k, v) in m.iter().filter(|(_, v)| !matches!(v, Ordered::Leaf(Value::Null))) {
            let text = || v.str().map(str::to_owned).ok_or_else(|| format!("structured_outputs: {k}: a text is wanted"));
            all.push(match k.as_str() {
                "json" => schema(v)?,
                "json_object" if *v == Ordered::Leaf(false.into()) => continue,
                "json_object" => Shape::Object,
                "regex" => Shape::Regex(text()?),
                "choice" => Shape::Choice(texts(v).ok_or("structured_outputs: choice: a list of texts is wanted")?),
                "grammar" => Shape::Grammar(text()?),
                "structural_tag" => tags(v)?,
                // (how it is worked out)
                "disable_any_whitespace" | "disable_additional_properties" | "whitespace_pattern" | "backend" | "disable_fallback" => continue,
                k => return Err(format!("structured_outputs: {k} is not supported (json, json_object, regex, choice, grammar, structural_tag)")),
            });
        }
    }
    if let Some(r) = b["guided_regex"].as_str().or(b["regex"].as_str()) {
        all.push(Shape::Regex(r.to_owned()));
    }
    if let Some(c) = b.get("guided_choice").filter(|c| !c.is_null()) {
        all.push(Shape::Choice(texts(&Ordered::from(c)).ok_or("guided_choice: a list of texts is wanted")?));
    }
    if let Some(g) = b["guided_grammar"].as_str().or(b["grammar"].as_str()).or(b["ebnf"].as_str()).filter(|g| !g.trim().is_empty()) {
        all.push(Shape::Grammar(g.to_owned()));
    }
    if all.len() > 1 {
        return Err("more than one format for the answer".into());
    }
    Ok(all.pop())
}

/// Adapters: [{"name" or "id", "strength" or "scale"}, ..], {"name": strength, ..}, or a name (SGLang's `lora_path`).
fn lora(b: &Value) -> Out<Option<Vec<(String, f64)>>> {
    let bad = || "lora: [{\"name\": .., \"strength\": ..}, ..] is wanted".to_owned();
    let Some(v) = ["lora", "loras", "lora_path"].iter().find_map(|k| b.get(*k)).filter(|v| !v.is_null()) else { return Ok(None) };
    let x = |v: &Value| v.as_f64().filter(|x| x.abs() <= 100.0).ok_or_else(bad);
    Ok(Some(match v {
        Value::String(s) => vec![(s.clone(), 1.0)],
        Value::Object(o) => o.iter().map(|(k, v)| Ok((k.clone(), x(v)?))).collect::<Out<_>>()?,
        Value::Array(a) => a
            .iter()
            .map(|e| {
                let name = e["name"].as_str().map(str::to_owned).or_else(|| e["id"].as_u64().map(|i| i.to_string())).or_else(|| e.as_str().map(str::to_owned)).ok_or_else(bad)?;
                Ok((name, e.get("strength").or(e.get("scale")).map_or(Ok(1.0), x)?))
            })
            .collect::<Out<_>>()?,
        _ => return Err(bad()),
    }))
}

/// The likeliest tokens asked for at each place: `logprobs` true with `top_logprobs`, or (completions) a number.
fn probs(b: &Value) -> Out<Option<u32>> {
    let n = match &b["logprobs"] {
        Value::Bool(false) | Value::Null => {
            return if b["top_logprobs"].as_u64().is_some_and(|n| n > 0) && b["logprobs"] == false { Err("top_logprobs goes with logprobs: true".into()) } else { Ok(None) };
        }
        Value::Bool(true) => b["top_logprobs"].as_u64().unwrap_or(0),
        v => v.as_u64().ok_or("logprobs: true, false or a number")?,
    };
    if n > TOP { Err(format!("logprobs: at most {TOP} at a place")) } else { Ok(Some(n as u32)) }
}

/// Fields that go to the engine as numbers under the same name, their ranges, and other servers' names for them.
const NUMBERS: &[(&str, &[&str], f64, f64)] = &[
    ("frequency_penalty", &[], -100.0, 100.0),
    ("typical_p", &[], 0.0, 1.0),
    ("top_n_sigma", &[], -1.0, 1e6),
    ("xtc_probability", &[], 0.0, 1.0),
    ("xtc_threshold", &[], 0.0, 1.0),
    ("dry_multiplier", &[], 0.0, 100.0),
    ("dry_base", &[], 1.0, 100.0),
    ("dynatemp_range", &[], 0.0, 100.0),
    ("dynatemp_exponent", &[], 0.0, 100.0),
    ("mirostat_tau", &[], 0.0, 100.0),
    ("mirostat_eta", &[], 0.0, 10.0),
];
const WHOLE: &[(&str, &[&str], i64, i64)] =
    &[("min_tokens", &["min_new_tokens", "n_min"], 0, i32::MAX as i64), ("repeat_last_n", &[], -1, i32::MAX as i64), ("dry_allowed_length", &[], 1, 1 << 20), ("dry_penalty_last_n", &[], -1, i32::MAX as i64), ("mirostat", &["mirostat_mode"], 0, 2)];

impl Asked {
    /// `body`: the request as it came, for the order of a schema's keys.
    pub fn read(b: &Value, body: &[u8]) -> Out<Self> {
        let mut me = Self { shape: shape_of(b, body)?, logprobs: probs(b)?, ..Default::default() };
        let given = |k: &str, others: &[&str]| std::iter::once(&k).chain(others).find_map(|k| b.get(*k).filter(|v| !v.is_null()).cloned());
        for (k, others, lo, hi) in NUMBERS {
            if let Some(v) = given(k, others) {
                let x = v.as_f64().filter(|x| (*lo..=*hi).contains(x)).ok_or_else(|| format!("{k}: a number from {lo} to {hi} is wanted"))?;
                me.more.insert((*k).into(), json!(x));
            }
        }
        for (k, others, lo, hi) in WHOLE {
            if let Some(v) = given(k, others) {
                let x = v.as_i64().filter(|x| (*lo..=*hi).contains(x)).ok_or_else(|| format!("{k}: a whole number from {lo} on is wanted"))?;
                me.more.insert((*k).into(), json!(x));
            }
        }
        // {"token": x} (OpenAI), [[token, x], ..] (llama.cpp; false: never)
        let mut bias = Vec::new();
        let x = |v: &Value| if *v == false { Some(-1e30) } else { v.as_f64().map(|x| x.clamp(-1e30, 1e30)) };
        let bad = || "logit_bias: numbers by token are wanted ({\"token\": x})".to_owned();
        match b.get("logit_bias") {
            Some(Value::Object(o)) => {
                for (t, v) in o {
                    bias.push(json!([t.parse::<u32>().map_err(|_| bad())?, x(v).ok_or_else(bad)?]));
                }
            }
            Some(Value::Array(a)) => {
                for e in a {
                    bias.push(json!([e[0].as_u64().filter(|t| *t < 1 << 31).ok_or_else(bad)?, x(&e[1]).ok_or_else(bad)?]));
                }
            }
            Some(Value::Null) | None => {}
            _ => return Err(bad()),
        }
        if !bias.is_empty() {
            me.more.insert("logit_bias".into(), Value::Array(bias));
        }
        me.lora = lora(b)?;
        me.stop_ids = b["stop_token_ids"].as_array().map(|a| a.iter().filter_map(|t| t.as_u64()).map(|t| t as u32).collect()).unwrap_or_default();
        me.keep_stop = b["include_stop_str_in_output"] == true;
        me.prompt_logprobs = match &b["prompt_logprobs"] {
            Value::Null | Value::Bool(false) => None,
            Value::Bool(true) => Some(0),
            v => Some(v.as_u64().filter(|n| *n <= TOP).ok_or_else(|| format!("prompt_logprobs: a number up to {TOP} is wanted"))? as u32),
        };
        if let Some(v) = b.get("n").filter(|v| !v.is_null()) {
            me.n = v.as_u64().filter(|n| (1..=ANSWERS).contains(n)).ok_or_else(|| format!("n: a number from 1 to {ANSWERS} is wanted"))? as usize;
        }
        if b["best_of"].as_u64().is_some_and(|n| n > me.n.max(1) as u64) {
            return Err("best_of beyond n is not supported".into());
        }
        me.one_call = b["parallel_tool_calls"] == false || b["tool_choice"]["disable_parallel_tool_use"] == true;
        me.budget = b
            .get("thinking_token_budget")
            .or(b.get("thinking_budget_tokens"))
            .or(b.get("thinking_budget"))
            .or(b["thinking"].get("budget_tokens"))
            .or(b["chat_template_kwargs"].get("thinking_budget"))
            // (-1: none)
            .and_then(Value::as_u64)
            .map(|n| n.min(i32::MAX as u64) as u32);
        Ok(me)
    }

    /// What it does not say as `d` has it, of what a model is told once for all requests.
    pub fn or(&mut self, d: &Asked) {
        for (k, v) in &d.more {
            self.more.entry(k.as_str()).or_insert_with(|| v.clone());
        }
        if self.shape.is_none() && self.must.is_none() {
            self.shape = d.shape.clone();
        }
        self.budget = self.budget.or(d.budget);
    }

    /// What `tool_choice` says of `tools`: those the model hears of (a list of allowed ones), and whether one has to be called.
    pub fn choose(&mut self, choice: &Value, tools: &mut Vec<Tool>) -> Out<()> {
        let name = |c: &Value| c["function"]["name"].as_str().or(c["name"].as_str()).map(str::to_owned);
        self.must = match choice {
            Value::Null => None,
            Value::String(s) if s == "required" || s == "any" => Some(Must::Call(None)),
            Value::String(s) if s == "auto" || s == "none" => None,
            c => match c["type"].as_str() {
                Some("auto" | "none") => None,
                Some("any" | "required") => Some(Must::Call(None)),
                Some("function" | "tool" | "custom") => Some(Must::Call(Some(name(c).ok_or("tool_choice: the function has no name")?))),
                Some("allowed_tools") => {
                    let a = if c["allowed_tools"].is_object() { &c["allowed_tools"] } else { c };
                    let of: Vec<String> = a["tools"].as_array().ok_or("tool_choice: allowed_tools without tools")?.iter().filter_map(name).collect();
                    tools.retain(|t| of.contains(&t.name));
                    (a["mode"] == "required").then_some(Must::Call(None))
                }
                _ => return Err(format!("tool_choice {c}: auto, none, required or a function is wanted")),
            },
        };
        match &self.must {
            Some(Must::Call(Some(n))) if !tools.iter().any(|t| t.name == *n) => Err(format!("tool_choice: there is no function {n} among the tools")),
            Some(_) if tools.is_empty() => Err("tool_choice asks for a call, but there are no tools".into()),
            _ => Ok(()),
        }
    }

    /// The fields the engine gets besides the usual ones. `opened`: the prompt ends inside the thinking; `adapters`: the names it was started with.
    pub fn fields(&self, w: &Words, tools: &[Tool], opened: bool, adapters: &[String]) -> Out<Map<String, Value>> {
        let mut m = self.more.clone();
        if let Some(l) = &self.lora {
            let of = |n: &String| adapters.iter().find(|a| *a == n).or_else(|| adapters.get(n.parse::<usize>().ok()?)).ok_or_else(|| if adapters.is_empty() { "lora: this model was started without adapters".to_owned() } else { format!("lora: there is no adapter {n} ({})", adapters.join(", ")) });
            m.insert("lora".into(), Value::Object(l.iter().map(|(n, x)| Ok((of(n)?.clone(), json!(x)))).collect::<Out<_>>()?));
        }
        if let Some(n) = self.logprobs {
            m.insert("logprobs".into(), json!(n));
        }
        if let Some(n) = self.prompt_logprobs {
            m.insert("prompt_logprobs".into(), json!(n));
        }
        let ends = w.thinking_tokens();
        let opens = !opened && w.opens_thinking() && ends.is_some();
        if let (Some(most), true) = (self.budget, opened || opens) {
            let (open, close, last) = ends.as_ref().ok_or("this model's thinking has no token that ends it: no budget can be kept")?;
            let mut think = json!({"open": open, "close": close, "in": opened, "most": most, "then": last});
            if w.marks().is_some() {
                // (its answer begins with the same token: the thinking the prompt has begun is the one that counts)
                think["open"] = json!(-1);
            }
            m.insert("think".into(), think);
        }
        let Some((text, call)) = self.grammar(w, tools, opened)? else { return Ok(m) };
        let mut g = json!({"text": text});
        if let Some(t) = call {
            // (behind the token that opens a call, each time)
            (g["after"], g["again"]) = (json!(t), json!(true));
        } else if opened {
            g["after"] = json!(ends.ok_or("this model's thinking has no token that ends it: where its answer begins cannot be told")?.1);
        } else if let (true, Some((open, close, _)), None) = (opens, &ends, w.marks()) {
            g["text"] = json!(shape::behind_thinking(&text, *open, *close));
        }
        m.insert("grammar".into(), g);
        Ok(m)
    }

    /// The answer's grammar, and the token it stands behind where it is a call's.
    fn grammar(&self, w: &Words, tools: &[Tool], opened: bool) -> Out<Option<(String, Option<u32>)>> {
        const CALLS: &str = "this model writes its calls in a way that cannot be asked for (tool_choice: auto and none only)";
        if self.must.is_some() && self.shape.is_some() {
            return Err("tool_choice asks for a call and the format for something else".into());
        }
        if let Some(m) = w.marks() {
            return Ok(self.in_messages(w, m, tools, opened)?.map(|t| (t, None)));
        }
        if let Some(must) = &self.must {
            return shape::calls(w.calls_way().ok_or(CALLS)?, tools, must, !self.one_call, None).map(|t| Some((t, None)));
        }
        let lead = opened || w.opens_thinking();
        let text = match (&self.shape, tools.is_empty()) {
            (None, _) => {
                let strict = tools.iter().any(|t| t.strict);
                return match w.calls_way().zip(w.call_token()).filter(|_| strict) {
                    Some((way, t)) => shape::calls(way, tools, &Must::Fit, false, None).map(|g| Some((g, Some(t)))),
                    None => Ok(None),
                };
            }
            // (which says itself where its calls are)
            (Some(Shape::Tags(t)), _) => shape::structural(t, lead, &|t| w.token_of(t))?,
            // (functions are offered: a call, or an answer of this shape)
            (Some(Shape::Schema(s)), false) if w.calls_way().is_some() => shape::calls(w.calls_way().ok_or(CALLS)?, tools, &Must::Call(None), !self.one_call, Some(s))?,
            (Some(Shape::Object), false) if w.calls_way().is_some() => shape::calls(w.calls_way().ok_or(CALLS)?, tools, &Must::Call(None), !self.one_call, Some(&Ordered::Map(vec![("type".into(), Ordered::Leaf("object".into()))])))?,
            (Some(_), false) => return Err("functions and this format of the answer do not go together".into()),
            (Some(Shape::Schema(s)), true) => shape::schema(s, lead)?,
            (Some(Shape::Object), true) => shape::object(lead),
            (Some(Shape::Regex(r)), true) => shape::regex(r, lead)?,
            (Some(Shape::Choice(c)), true) => shape::choice(c, lead)?,
            (Some(Shape::Grammar(g)), true) => g.clone(),
        };
        Ok(Some((text, None)))
    }

    /// The grammar of a reply in messages (atem.rs), its thinking with it; `opened`: from behind the thinking the prompt has begun.
    fn in_messages(&self, w: &Words, m: shape::Marks, tools: &[Tool], opened: bool) -> Out<Option<String>> {
        use shape::Reply;
        let any = Ordered::Map(vec![("type".into(), Ordered::Leaf("object".into()))]);
        let text;
        let what = match (&self.must, &self.shape) {
            (Some(must), _) => Reply::Calls(must),
            (None, None) if tools.iter().any(|t| t.strict) => Reply::Calls(&Must::Fit),
            (None, None) => return Ok(None),
            (None, Some(Shape::Schema(s))) if !tools.is_empty() => Reply::Either(s),
            (None, Some(Shape::Object)) if !tools.is_empty() => Reply::Either(&any),
            (None, Some(_)) if !tools.is_empty() => return Err("functions and this format of the answer do not go together".into()),
            (None, Some(s)) => {
                text = match s {
                    Shape::Schema(s) => shape::schema(s, false)?,
                    Shape::Object => shape::object(false),
                    Shape::Regex(r) => shape::regex(r, false)?,
                    Shape::Choice(c) => shape::choice(c, false)?,
                    Shape::Grammar(g) => g.clone(),
                    Shape::Tags(t) => shape::structural(t, false, &|t| w.token_of(t))?,
                };
                Reply::Form(&text)
            }
        };
        shape::messages(m, opened, tools, &what, !self.one_call).map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(v: Value) -> Out<Asked> {
        Asked::read(&v, v.to_string().as_bytes())
    }

    #[test]
    fn formats_by_every_name() {
        let s = json!({"type": "object", "properties": {"b": {"type": "integer"}, "a": {"type": "string"}}});
        let want = Shape::Schema(Ordered::from(&s));
        for v in [
            json!({"response_format": {"type": "json_schema", "json_schema": {"name": "x", "strict": true, "schema": s}}}),
            json!({"response_format": {"type": "json_object", "schema": s}}),
            json!({"structured_outputs": {"json": s}}),
            json!({"guided_json": s.to_string()}),
            json!({"json_schema": s}),
            json!({"output_config": {"format": {"type": "json_schema", "schema": s}}}),
            json!({"output_format": {"type": "json_schema", "schema": s}}),
            json!({"text": {"format": {"type": "json_schema", "name": "x", "schema": s}}}),
        ] {
            assert_eq!(read(v.clone()).unwrap().shape, Some(want.clone()), "{v}");
        }
        assert_eq!(read(json!({"response_format": {"type": "json_object"}})).unwrap().shape, Some(Shape::Object));
        assert_eq!(read(json!({"structured_outputs": {"choice": ["a", "b"], "regex": null}})).unwrap().shape, Some(Shape::Choice(vec!["a".into(), "b".into()])));
        assert_eq!(read(json!({"guided_regex": "a+"})).unwrap().shape, Some(Shape::Regex("a+".into())));
        assert_eq!(read(json!({"grammar": "root ::= \"a\""})).unwrap().shape, Some(Shape::Grammar("root ::= \"a\"".into())));
        for v in [json!({"response_format": {"type": "text"}}), json!({"grammar": ""}), json!({"text": {"verbosity": "low"}}), json!({"output_config": {"effort": "low"}}), json!({})] {
            assert_eq!(read(v.clone()).unwrap().shape, None, "{v}");
        }
        for v in [json!({"response_format": {"type": "json_schema"}}), json!({"response_format": {"type": "structural_tag"}}), json!({"guided_json": {}, "guided_regex": "a"}), json!({"guided_choice": [1]})] {
            assert!(read(v.clone()).is_err(), "{v}");
        }
        // (the order the schema was written in, not the alphabet's)
        let a = Asked::read(&json!({"json_schema": {}}), br#"{"json_schema": {"type": "object", "properties": {"b": {}, "a": {}}}}"#).unwrap();
        let Some(Shape::Schema(s)) = a.shape else { panic!() };
        assert_eq!(s.dump(), r#"{"type": "object", "properties": {"b": {}, "a": {}}}"#);
    }

    #[test]
    fn numbers_and_probabilities() {
        let a = read(json!({"frequency_penalty": 0.5, "min_tokens": 3, "logit_bias": {"5": -100, "7": 1.5}, "n": 3, "logprobs": true, "top_logprobs": 4, "stop_token_ids": [1, 2], "prompt_logprobs": 1, "thinking_token_budget": 100})).unwrap();
        assert_eq!(a.more["frequency_penalty"], 0.5);
        assert_eq!(a.more["min_tokens"], 3);
        assert_eq!(a.more["logit_bias"], json!([[5, -100.0], [7, 1.5]]));
        assert_eq!((a.n, a.logprobs, a.prompt_logprobs, a.budget, a.stop_ids), (3, Some(4), Some(1), Some(100), vec![1, 2]));
        assert_eq!(read(json!({"logprobs": 5})).unwrap().logprobs, Some(5));
        for v in [json!({"lora": [{"name": "a", "scale": 0.5}]}), json!({"loras": {"a": 0.5}}), json!({"lora": [{"name": "a", "strength": 0.5}]})] {
            assert_eq!(read(v.clone()).unwrap().lora, Some(vec![("a".to_owned(), 0.5)]), "{v}");
        }
        assert_eq!(read(json!({"lora": [{"id": 1}]})).unwrap().lora, Some(vec![("1".to_owned(), 1.0)]));
        assert!(read(json!({"lora": 3})).is_err() && read(json!({"lora": [{}]})).is_err());
        assert_eq!(read(json!({"logit_bias": [[5, false]]})).unwrap().more["logit_bias"], json!([[5, -1e30]]));
        assert_eq!(read(json!({"thinking": {"type": "enabled", "budget_tokens": 2048}})).unwrap().budget, Some(2048));
        for v in [json!({"n": 0}), json!({"n": 99}), json!({"typical_p": 2}), json!({"min_tokens": -1}), json!({"logit_bias": {"x": 1}}), json!({"logprobs": 1000}), json!({"n": 1, "best_of": 3}), json!({"mirostat": 3}), json!({"frequency_penalty": "a"})] {
            assert!(read(v.clone()).is_err(), "{v}");
        }
    }

    #[test]
    fn a_function_that_has_to_be_called() {
        let tool = |n: &str| Tool::openai(Ordered::from(&json!({"type": "function", "function": {"name": n, "parameters": {"type": "object", "properties": {}}}}))).unwrap();
        let ask = |c: Value| {
            let (mut a, mut t) = (Asked::default(), vec![tool("f"), tool("g")]);
            a.choose(&c, &mut t).map(|()| (a.must, t.len()))
        };
        for c in [json!("required"), json!("any"), json!({"type": "any"})] {
            assert_eq!(ask(c), Ok((Some(Must::Call(None)), 2)));
        }
        for c in [json!({"type": "function", "function": {"name": "g"}}), json!({"type": "tool", "name": "g"}), json!({"type": "function", "name": "g"})] {
            assert_eq!(ask(c), Ok((Some(Must::Call(Some("g".into()))), 2)));
        }
        for c in [json!("auto"), json!(null), json!({"type": "auto"})] {
            assert_eq!(ask(c), Ok((None, 2)));
        }
        assert_eq!(ask(json!({"type": "allowed_tools", "allowed_tools": {"mode": "required", "tools": [{"type": "function", "function": {"name": "f"}}]}})), Ok((Some(Must::Call(None)), 1)));
        assert!(ask(json!({"type": "function", "function": {"name": "h"}})).is_err() && ask(json!(3)).is_err());
        assert!(Asked::default().choose(&json!("required"), &mut Vec::new()).is_err());
    }
}
